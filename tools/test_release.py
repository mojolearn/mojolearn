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
import native_archive  # noqa: E402
import release_capi as RC  # noqa: E402
import release_core_columns as CC  # noqa: E402
import core_verify_admit as A  # noqa: E402

COMMIT = "c" * 40
VERSION = "0.9.2"
LANES = ("estimator:KMeans", "function:wilcoxon")
#: (lane w501) THE FROZEN TREE is a real git worktree: the tests of go() below run in the checkout instead, and the
#: tree's own tests (test_the_frozen_tree_*) call this
REAL_ENSURE_TREE = RC.Release.ensure_tree
#: (lane w505) THE COLUMN RECORDS IN R2: the real map mints presigned URLs with this machine's R2 credentials and lists
#: the bucket; every test runs with no map (as a machine with no credentials), and the map's own test below takes the
#: real method over a stubbed column_records
REAL_RECORDS_MAP = RC.Release.records_map


@pytest.fixture(autouse=True)
def _no_frozen_tree(monkeypatch):
    import contextlib
    monkeypatch.setattr(RC.Release, "ensure_tree", lambda self: None)
    monkeypatch.setattr(RC.Release, "records_map",
                        lambda self, columns, library_sha=None: contextlib.nullcontext(None))
    # (lane w506) no test adds to the real record of step durations (tools/release_tool/status.py note_timing)
    monkeypatch.setattr(RC.STATUS, "note_timing", lambda *a, **k: None)


def put(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc, indent=1, sort_keys=True))
    return path


def evidence(column, outcome="MATCHED", exit_code=0, version=VERSION, vendor=None, **selection):
    cells = [dict(kind=1, lane=lane, outcome=outcome, digest="%064x" % i, reference="" if outcome == "OWED"
                  else "%064x" % i, ns=10 + i) for i, lane in enumerate(LANES)]
    cpu = CC.RT.is_cpu_column(column)
    doc = {"format": CC.EVIDENCE_FORMAT,
           "provenance": dict(version=version, numeric_mode="identical", device_code=1 if cpu else 3,
                              vendor=vendor or ("cpu" if cpu else CC.COLUMNS[column][3]), schema_hash=7),
           "selection": selection, "cells": cells, "counts": {outcome.lower(): len(cells)}, "verdict": "x",
           "exit": exit_code}
    if cpu:
        # (audit w525a) the machine the column tool's document says (core_verify_merge.py; admit checks it)
        row = CC.RT.CPU_COLUMNS[column]
        doc["machine"] = {"system": {"linux": "Linux", "macos": "Darwin"}[row["platform"]], "arch": row["arch"]}
    return doc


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
    (evidence("cuda", version="0.9.1"), "version 0.9.1, not 0.9.2"),
    (evidence("cuda", vendor="hip"), "vendor 'hip', not 'cuda'"),
    (evidence("cuda", tamper=True), "a tampered run"),
    (evidence("cuda", quick=True), "a partial run"),
    ({"format": "something else"}, "is not the core verify's evidence document"),
])
def test_a_document_that_is_not_this_columns_full_run_is_blocked(tmp_path, doc, why):
    row = CC.evidence_row("cuda", put(tmp_path / "c.json", doc), VERSION)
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


def test_the_arm_cpu_column_is_a_cpu_column_checked_against_the_same_digests(tmp_path):
    """(lane w525; AGENTS.md "Two CPU architectures at the release") the Arm CPU column's document is of the host
    library (vendor cpu): its ledger row passes; a document of a GPU column under its word is blocked; and a lane whose
    Arm digest is not the x86 one is NOT ADMITTED, named, never taken as a reference."""
    arm = "cpu-arm64-macos"
    assert CC.RT.release_columns()[arm] == ("host", "mojolearn_core") and arm not in CC.COLUMNS   # (audit w525a)
    row = CC.evidence_row(arm, put(tmp_path / "a.json", evidence(arm)), VERSION)
    assert row["status"] == "passed" and row["column"] == arm
    gpu = dict(evidence(arm), provenance=dict(evidence(arm)["provenance"], device_code=3))
    assert CC.evidence_row(arm, put(tmp_path / "g.json", gpu), VERSION)["status"] == "blocked-provenance"
    with pytest.raises(A.Refused):
        A.admit(VERSION, {"cpu": str(put(tmp_path / "c.json", evidence("cpu"))), arm: str(tmp_path / "g.json")})
    moved = evidence(arm)
    moved["cells"][0] = dict(moved["cells"][0], digest="f" * 64, outcome="DIFFERS")
    doc = A.admit(VERSION, {"cpu": str(tmp_path / "c.json"), arm: str(put(tmp_path / "m.json", moved))})
    assert doc["verdict"] == "NOT ADMITTED" and [d["lane"] for d in doc["disagree"]] == [LANES[0]]
    assert sorted(doc["disagree"][0]["digests"]) == ["cpu", arm]
    # (audit w525a) a CPU column is its machine: an Arm document that says x86-64 Linux, or says no machine, is refused
    for machine in ({"system": "Linux", "arch": "x86_64"}, None):
        x86 = dict(evidence(arm), machine=machine) if machine else {k: v for k, v in evidence(arm).items()
                                                                     if k != "machine"}
        with pytest.raises(A.Refused) as e:
            A.admit(VERSION, {"cpu": str(tmp_path / "c.json"), arm: str(put(tmp_path / "x.json", x86))})
        assert "Arm macOS" in str(e.value)


def test_release_py_column_names_map_to_the_admit_words(tmp_path):
    names = {"cpu": "cpu", "apple": "metal", "nvidia": "cuda", "amd": "hip"}   # one column per vendor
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


def test_a_wrong_answer_every_column_shares_is_not_admitted(tmp_path):
    # 2026-12-14 (Andrew: "imagine every vendor returning exactly the same incorrect answer"): every column gives one
    # digest per lane, and one lane's answer is WRONG on all of them: the digests agree, the release is not admitted
    docs = {c: evidence(c) for c in ("cpu", "hip")}
    for c in docs:
        docs[c]["cells"][0]["answer"] = "WRONG"
        docs[c]["cells"][0]["answer_text"] = "its answer 'score'[0] is 0.5, its case states 0.94860813704496788"
        docs[c]["cells"][1]["answer"] = "CORRECT"
    reports, admit = admitted(tmp_path, docs)
    doc = json.loads(admit.read_text())
    assert doc["exit"] == 1 and doc["verdict"] == "NOT ADMITTED" and not doc["disagree"]
    assert sorted((w["lane"], w["column"]) for w in doc["wrong"]) == [("estimator:KMeans", "cpu"),
                                                                     ("estimator:KMeans", "hip")]
    assert doc["columns"]["cpu"]["answers"] == {"WRONG": 1, "CORRECT": 1}
    ok, reasons = CC.ready(CC.ledger(VERSION, reports, admit, required=("cpu", "hip")))
    assert not ok


def test_an_unjudged_answer_of_a_lane_that_ran_is_not_admitted(tmp_path):
    # 2026-12-15: a lane that gave its digest with its stated expectations left unjudged is no pass
    # (core/verify_documents.mojo `answer_counted`); a lane not on a column is not judged there and is no failure
    docs = {c: evidence(c) for c in ("cpu", "hip")}
    for c in docs:
        docs[c]["cells"][0]["answer"] = "UNJUDGED"
        docs[c]["cells"][1]["answer"] = "CORRECT"
    reports, admit = admitted(tmp_path, docs)
    doc = json.loads(admit.read_text())
    assert doc["exit"] == 1 and len(doc["wrong"]) == 2
    assert all("not judged" in w["text"] for w in doc["wrong"])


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
    wheel_src = tmp_path / "box" / ("mojolearn_core-%s-py3-none-manylinux_2_28_x86_64.whl" % VERSION)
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
    # the release-only workflows' dispatch (verify-smoke.yml, adapter-tests.yml) is recorded, never sent
    import verify_smoke_dispatch as VS
    sent = []
    monkeypatch.setattr(VS, "dispatch", lambda wheel_dir, **kw: sent.append((Path(wheel_dir), kw)) or "tok123")
    # THE INSTALL ROWS are written from the job's install-checks/ (release_installs, its own tests below): recorded here
    installs = []
    monkeypatch.setattr(RC.Release, "release_installs",
                        lambda self, job, dest: installs.append(job) or "every language's install check green (stub)")
    # THE NATIVE ARCHIVES are taken from the job's native/ (release_native, its own test below): recorded here
    natives = []
    monkeypatch.setattr(RC.Release, "release_native",
                        lambda self, job, dest: natives.append(job) or "native archives (stub)")
    # THE FAST CHECKS' PROGRAMS likewise (release_fast: tools/tests/test_fast_tier.py)
    monkeypatch.setattr(RC.Release, "release_fast", lambda self, job, dest: "fast check programs (stub)")
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                      plan=False, refreeze=False))
    r.sent = sent
    r.installs = installs
    r.natives = natives
    r.state["commit"] = COMMIT
    r.state["steps"]["build-linux"] = dict(status="owed", line="submitted", job="cpc1-1", tag="cpuchk-1")
    return r


def test_build_linux_takes_a_verified_cpu_column(tmp_path, monkeypatch):
    r = fake_build(tmp_path, monkeypatch, evidence("cpu"))
    line = r.step_build_linux()
    assert "green" in line and (r.rel / "reports" / "cpu.json").is_file()
    # the job's install checks become the install rows before anything is dispatched
    assert r.installs == ["cpc1-1"] and "install check green" in line
    assert r.natives == ["cpc1-1"] and "native archives" in line   # the job's native archives kept for the candidate
    # green: the release-only workflows are dispatched once, with the frozen sha and the version (lane w13-ci)
    # (lane w501) on the freeze branch, never the checkout's HEAD ("No ref found for: HEAD" from a detached checkout)
    assert r.sent == [(r.dist("linux"), {"ref": "release/%s-frozen-%s" % (VERSION, COMMIT[:10]), "commit": COMMIT,
                                         "release": VERSION})] and "tok123" in line
    assert "tok123" in r.step_build_linux() and len(r.sent) == 1   # the token kept: never a second dispatch


def test_build_linux_dispatches_nothing_until_green(tmp_path, monkeypatch):
    r = fake_build(tmp_path, monkeypatch, evidence("cpu", "OWED", 5))
    with pytest.raises(RC.Owed):
        r.step_build_linux()
    assert r.sent == []


def test_a_measurement_build_dispatches_no_workflow(tmp_path, monkeypatch):
    # (before lane w13-ci every measurement build dispatched verify-smoke.yml and adapter-tests.yml: release-only now)
    assert "step_build_linux" not in RC.Candidate.__dict__
    r = fake_build(tmp_path, monkeypatch, None)
    monkeypatch.setattr(RC, "read_versions", lambda: {"adapter": VERSION})
    c = RC.Candidate(argparse.Namespace(commit=COMMIT, modes="", macos_libs="", publish=None, only="build-linux",
                                        redo="", plan=False, refreeze=False, version="", record_all=False))
    c.state["steps"]["build-linux"] = dict(status="owed", line="submitted", job="cpc1-1", tag="cpuchk-1")
    assert "green" in c.step_build_linux() and r.sent == []
    assert r.installs == []   # a measurement build runs no install check and writes no install row
    assert r.natives == []    # and takes no native archive


class _Submitted(Exception):
    pass


@pytest.mark.parametrize("candidate", [False, True])
def test_strict_verify_is_the_release_builds_word_only(tmp_path, monkeypatch, candidate):
    # lane w19-core: tools/ops/capi_release_build_job.sh exported MOJOLEARN_VERIFY_STRICT=1 for every
    # `cpu_central.sh build`, so a light development / measurement build reported stale verify references as failures.
    # Now the release's build passes --strict (with --full-verify); a measurement build passes neither
    r = fake_build(tmp_path, monkeypatch, None)
    if candidate:
        monkeypatch.setattr(RC, "read_versions", lambda: {"adapter": VERSION})
        r = RC.Candidate(argparse.Namespace(commit=COMMIT, modes="", macos_libs="", publish=None, only="build-linux",
                                            redo="", plan=False, refreeze=False, version="", record_all=False))
    r.state["steps"].pop("build-linux", None)
    seen = []

    def run(cmd, log, env=None, check=True, cwd=None):
        seen.append([str(c) for c in cmd])
        raise _Submitted()
    monkeypatch.setattr(RC, "run", run)
    with pytest.raises(_Submitted):
        r.step_build_linux()
    cmd = seen[0]
    assert cmd[:3] == ["bash", "tools/cpu_central.sh", "build"]
    assert ("--strict" in cmd) is (not candidate) and ("--full-verify" in cmd) is (not candidate)
    # the job sets the strict word only from the flag's CAPI_VERIFY_STRICT; never unconditionally
    job = (RC.ROOT / "tools" / "ops" / "capi_release_build_job.sh").read_text()
    assert 'if [ "${CAPI_VERIFY_STRICT:-0}" = 1 ]; then' in job
    assert "\nexport MOJOLEARN_VERIFY_STRICT=1\n" not in job
    central = (RC.ROOT / "tools" / "cpu_central.sh").read_text()
    assert '--strict) jenv+=(--env "CAPI_VERIFY_STRICT=1")' in central


def test_the_release_workflow_dispatch_refuses_anything_but_a_release():
    import verify_smoke_dispatch as VS
    for commit, release in (("c" * 40, ""), ("c" * 40, "main"), ("abc123", VERSION), ("", VERSION)):
        with pytest.raises(SystemExit, match="release-only|40-hex"):
            VS.dispatch("/nonexistent", commit=commit, release=release)
    argv = VS.verify_smoke_argv("main", COMMIT, VERSION, "w.whl", "u", "d", "t")
    assert "release=" + VERSION in argv and "ref=" + COMMIT in argv
    assert not hasattr(VS, "adapter_tests_argv")   # (adapter-tests.yml went 2026-12-14: the forms test is the adapters')
    with pytest.raises(SystemExit):
        VS.main(["--wheel-dir", "/nonexistent"])   # the command line dispatches neither release-only workflow


def _audit_release(tmp_path, monkeypatch, verdict):
    """A Release frozen at COMMIT with a Linux and a macOS wheel, whose capi_wheel audit passes (fake run) and whose
    verify-smoke run reads as VERDICT (state, line); returns (release, the verdict calls)."""
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    monkeypatch.setattr(RC, "run", lambda cmd, log, env=None, check=True, cwd=None: 0)
    import verify_smoke_dispatch as VS
    calls = []
    monkeypatch.setattr(VS, "smoke_verdict", lambda *a, **k: calls.append(a) or verdict)
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                      plan=False, refreeze=False))
    r.state["commit"] = COMMIT
    for platform in ("linux", "macos"):
        put(r.dist(platform) / ("mojolearn-%s-%s.whl" % (VERSION, platform)), "w")
    r.state["steps"]["build-linux"] = dict(status="done", line="cpc1-1 green; release workflows dispatched "
                                           "(verify-smoke.yml; run-name token 0123456789ab)", job="cpc1-1",
                                           verify_smoke="0123456789ab")
    return r, calls


def test_the_audit_step_stops_the_release_until_the_verify_smoke_is_green(tmp_path, monkeypatch):
    # lane w483: build-linux dispatched verify-smoke.yml and it only reported; its red was passed over. The audit step
    # now reads that ONE run by its token and stops the release on it (no rerun, no new workflow)
    r, calls = _audit_release(tmp_path, monkeypatch, ("green", "verify-smoke.yml run 7 concluded success"))
    line = r.step_audit()
    assert "2 wheels audited" in line and "verify smoke is green" in line
    assert calls == [(VERSION, COMMIT, "0123456789ab", RC.REPO)]
    r, _ = _audit_release(tmp_path, monkeypatch, ("running", "verify-smoke.yml run 7 is in_progress"))
    with pytest.raises(RC.Owed, match="has not concluded"):
        r.step_audit()
    for state in ("red", "missing"):
        r, _ = _audit_release(tmp_path, monkeypatch, (state, "the smoke's failed steps: core-verify adapters"))
        with pytest.raises(RC.Failed, match="core-verify adapters"):
            r.step_audit()
    # no token yet: owed, never green
    r, calls = _audit_release(tmp_path, monkeypatch, ("green", "x"))
    r.state["steps"]["build-linux"] = dict(status="owed", line="submitted", job="cpc1-1")
    with pytest.raises(RC.Owed, match="not dispatched"):
        r.step_audit()
    assert calls == []
    # the token survives build-linux being marked done (KEPT), and an older record's line still names it
    assert "verify_smoke" in RC.KEPT
    r.state["steps"]["build-linux"] = dict(status="done", line="... run-name token fedcba987654)")
    assert r.smoke_token() == "fedcba987654"


def test_the_smoke_verdict_reads_the_one_run_by_its_token_and_names_the_failed_steps():
    import verify_smoke_dispatch as VS
    title = VS.run_name(VERSION, COMMIT, "0123456789ab")
    assert title == "verify-smoke %s %s 0123456789ab" % (VERSION, COMMIT)
    runs = [dict(databaseId=9, displayTitle="verify-smoke %s %s ffffffffffff" % (VERSION, COMMIT), status="completed",
                 conclusion="success", url="u9"),
            dict(databaseId=7, displayTitle=title, status="completed", conclusion="failure", url="u7")]
    jobs = {"jobs": [{"name": "smoke", "steps": [
        {"name": "Default-scorer probe (every public score, one process per class)", "conclusion": "success"},
        {"name": "The smoke (every step runs; SUMMARY.txt has each rc)", "conclusion": "failure"}]}]}
    log = ("smoke\tThe smoke\t2026-12-18T01:59:00Z core-verify rc=1 seconds=22\n"
           "smoke\tThe smoke\t2026-12-18T01:59:01Z overall rc=1 failed: core-verify adapters\r\n")
    seen = []

    def gh(argv):
        seen.append(argv)
        if argv[1:3] == ["run", "list"]:
            return json.dumps(runs)
        return json.dumps(jobs) if "--json" in argv else log
    state, line = VS.smoke_verdict(VERSION, COMMIT, "0123456789ab", "o/r", gh=gh)
    assert state == "red" and "run 7" in line and "concluded failure" in line
    assert "smoke: The smoke (every step runs; SUMMARY.txt has each rc)" in line and "Default-scorer" not in line
    assert line.endswith("the smoke's failed steps: core-verify adapters")
    assert seen[0][:7] == ["gh", "run", "list", "--repo", "o/r", "--workflow", VS.WORKFLOW]
    assert all("rerun" not in a for a in seen)   # read, never rerun
    runs[1].update(status="in_progress", conclusion="")
    assert VS.smoke_verdict(VERSION, COMMIT, "0123456789ab", "o/r", gh=gh)[0] == "running"
    runs[1].update(status="completed", conclusion="success")
    assert VS.smoke_verdict(VERSION, COMMIT, "0123456789ab", "o/r", gh=gh)[0] == "green"
    assert VS.smoke_verdict(VERSION, COMMIT, "000000000000", "o/r", gh=gh)[0] == "missing"
    # the workflow prints the smoke's verdict line, so a red run's failed-step log names the smoke's steps
    wf = (TOOLS.parent / ".github" / "workflows" / "verify-smoke.yml").read_text()
    smoke = wf[wf.index("- name: The smoke"):wf.index("- name: SUMMARY.txt")]
    assert "grep '^overall rc=' \"$RUNNER_TEMP/smoke-out/SUMMARY.txt\"" in smoke


def test_the_smoke_verdict_when_queued_cancelled_dispatched_twice_or_rerun():
    # audit w483a: every state the one run can be in. Queued (and every other not-completed status) is no verdict;
    # cancelled is red (no verdict was reached and nothing reruns it); a second run under the token is red, named; a
    # rerun attempt that went green does not hide a red earlier attempt, and a cancelled earlier attempt does not count
    import verify_smoke_dispatch as VS
    title = VS.run_name(VERSION, COMMIT, "0123456789ab")
    run = dict(databaseId=7, displayTitle=title, status="queued", conclusion="", url="u7", attempt=1)
    runs = [run]
    attempts = {}
    seen = []

    def gh(argv):
        seen.append(argv)
        if argv[1:3] == ["run", "list"]:
            return json.dumps(runs)
        if "--attempt" in argv:
            return json.dumps({"conclusion": attempts[int(argv[argv.index("--attempt") + 1])]})
        return json.dumps({"jobs": []}) if "--json" in argv else ""

    def verdict():
        return VS.smoke_verdict(VERSION, COMMIT, "0123456789ab", "o/r", gh=gh)
    for status in ("queued", "waiting", "pending", "requested", "in_progress"):
        run.update(status=status)
        assert verdict() == ("running", "verify-smoke.yml run 7 (u7) is %s" % status)
    run.update(status="completed", conclusion="cancelled")
    state, line = verdict()
    assert state == "red" and "concluded cancelled" in line
    run.update(conclusion="success", attempt=3)
    attempts.update({1: "failure", 2: "cancelled"})
    state, line = verdict()
    assert state == "red" and "attempt 1 concluded failure" in line and "attempt 2" not in line
    attempts.update({1: "cancelled"})
    assert verdict() == ("green", "verify-smoke.yml run 7 (u7) concluded success (attempt 3)")
    runs.append(dict(run, databaseId=8, url="u8", attempt=1))
    state, line = verdict()
    assert state == "red" and "2 verify-smoke.yml runs" in line and "7, 8" in line
    assert all("rerun" not in a for a in seen)   # read, never rerun


def test_the_smoke_token_survives_done_is_redispatched_by_redo_and_dropped_by_refreeze(tmp_path, monkeypatch, capsys):
    # audit w483a: through go() itself, the token build-linux's dispatch stored survives the step being marked done
    # (KEPT) and a rerun; `--redo build-linux` discards it, so the new dispatch's run is the one read; `--refreeze`
    # drops every step's record, so the new commit's build-linux dispatches its own run and the audit reads no old one
    import verify_smoke_dispatch as VS
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    tokens = iter(("0123456789ab", "ba9876543210"))
    monkeypatch.setattr(VS, "dispatch", lambda *a, **k: next(tokens))
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="build-linux",
                                      redo="", plan=False, refreeze=False))
    r.state["commit"] = COMMIT
    r.step_build_linux = lambda: "cpc1-1 green; " + r.dispatch_release_workflows(
        r.state["steps"].get("build-linux") or {"job": "cpc1-1"})
    r.go()
    st = r.state["steps"]["build-linux"]
    assert st["status"] == "done" and st["verify_smoke"] == "0123456789ab" and st["job"] == "cpc1-1"
    r.go()   # done: not dispatched again
    assert r.smoke_token() == "0123456789ab"
    r.args.redo = "build-linux"
    r.go()
    assert r.smoke_token() == "ba9876543210"
    # --refreeze (main) on the saved state: no step record, no token; the audit is owed until the new dispatch
    assert RC.main([VERSION, "--refreeze", "--plan"]) == 0
    capsys.readouterr()
    fresh = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                          plan=False, refreeze=False))
    assert fresh.state["steps"] == {} and "commit" not in fresh.state and fresh.smoke_token() == ""


def test_the_0_9_1_release_in_progress_resumes_on_its_dispatched_run(tmp_path, monkeypatch):
    # audit w483a: the 0.9.1 state (~/mojolearn-evidence/release/0.9.1/capi-state.json, read only) was written before
    # the token was KEPT: its build-linux record is {at, job, line, status, tag} and the token is only in the line.
    # The audit step reads that run (68ad9e0b7619, red at b26fb88), so the release stops on it; a --refreeze after the
    # fixes starts over with a new dispatch (the test above)
    r, calls = _audit_release(tmp_path, monkeypatch, ("red", "the smoke's failed steps: core-verify adapters"))
    r.state["steps"]["build-linux"] = dict(
        status="done", job="cpc1-0050", tag="t", at="2026-12-17T20:56:00Z",
        line="cpc1-0050 green; 4 Linux wheels in /x/dist/linux; every language's install check green "
             "(docs/tests/latest/verdicts-install.tsv); release workflows dispatched (verify-smoke.yml; run-name token "
             "68ad9e0b7619)")
    with pytest.raises(RC.Failed, match="core-verify adapters"):
        r.step_audit()
    assert calls == [(VERSION, COMMIT, "68ad9e0b7619", RC.REPO)]


@pytest.mark.parametrize("name", ["verify-smoke.yml"])
def test_the_release_only_workflows_take_a_release_sha_and_version_and_no_other_trigger(name):
    import yaml
    text = (TOOLS.parent / ".github" / "workflows" / name).read_text()
    wf = yaml.safe_load(text)
    on = wf.get("on", wf.get(True))
    assert set(on) == {"workflow_dispatch"}
    inputs = on["workflow_dispatch"]["inputs"]
    assert inputs["ref"]["required"] and inputs["release"]["required"]
    assert "RELEASE-ONLY" in text and "tools/release_capi.py" in text.split("\nname:")[0]
    job = next(iter(wf["jobs"].values()))
    first = job["steps"][0]
    assert "^[0-9a-f]{40}$" in first["run"] and first["env"]["RELEASE"] == "${{ inputs.release }}"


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
    for step in ("freeze-commit", "candidate", "gate-nvidia", "gate-amd", "admit"):
        assert RC.STEPS.index(step) < publish, step
    assert len(set(RC.STEPS)) == len(RC.STEPS)
    # (lane w501) the gates follow stage-linux and come before the Mac's audit, candidate and smoke, so one run submits
    # them before the Mac work; the full candidate is sealed before the admission. (lane w505) the fast pass is before
    # the freeze; the Apple build starts right after build-linux's submit (before the AMD gate holds the run); the
    # candidate needs only the audit, so the toolbox (GitHub) is dispatched before this Mac's Apple column
    S = RC.STEPS.index
    assert S("freeze-changelog") < S("fast-pass") < S("freeze-commit") < S("build-linux") < S("build-macos") \
        < S("stage-linux") < S("gate-nvidia") < S("gate-amd") < S("audit") < S("candidate") \
        < S("cpu-runners") < S("toolbox") \
        < S("smoke-macos") < S("admit") < S("publish") < S("published") < S("crates") < S("record")
    assert set(RC.PRE_FREEZE) == set(RC.STEPS[:RC.STEPS.index("freeze-commit") + 1])


@pytest.mark.parametrize("missing", ["gate-nvidia", "gate-amd", "admit", "toolbox", "cpu-runners"])
def test_publish_refuses_before_any_external_action_without_both_gates(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    calls = []
    monkeypatch.setattr(RC, "run", lambda cmd, *a, **kw: calls.append(cmd) or 0)
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish="pypi", only="", redo="",
                                      plan=False, refreeze=False))
    r.state["commit"] = COMMIT
    for step in ("audit", "smoke-macos", "candidate", "toolbox", "cpu-runners", "gate-nvidia", "gate-amd", "admit"):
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
    for step in ("audit", "smoke-macos", "candidate", "toolbox", "cpu-runners", "gate-nvidia", "gate-amd", "admit"):
        r.state["steps"][step] = dict(status="done", line="fixture")
    r.ledger = lambda: (True, [])
    # (audit w501a: publish reads the gated bytes and the carried evidence again; their own tests are below; lane w505:
    # and each gate's own fast table, whose test is below too)
    r.gated_problems = lambda: []
    r.carried_problems = lambda: []
    r.fast_owed = lambda vendor: []
    r.gated = []
    monkeypatch.setattr(RC.VT, "release_gate",
                        lambda repo, sha, columns, install=False, brew=None, native="", devices=False:
                        r.gated.append(devices) or (True, []))
    # (lane w22-tools: the verdict table's upload to the candidate, a gh call, recorded instead of run)
    r.uploads = []
    r.seal_candidate = lambda tables: r.uploads.append(tables)
    # (lane w506) the one readiness gate of every channel has its own tests (tools/tests/test_release_channels.py)
    r.readiness_gate = lambda: "every channel is ready"
    r.records_commit = lambda: "a" * 40
    r.push_channel_ref = lambda: r.channel_ref
    return r


def test_the_gated_verdict_table_goes_with_the_candidate_before_any_publish(tmp_path, monkeypatch):
    # lane w22-tools: release-provenance.yml gates the candidate's verdicts.tsv for its own commit, so the table must be
    # on the candidate before the workflow is dispatched
    r = _publish_ready(tmp_path, monkeypatch, "testpypi")
    order = []
    r.gh_run = lambda workflow, inputs, log: order.append(("dispatch", len(r.uploads))) or "1"
    r.step_publish()
    assert len(r.uploads) == 1
    directory = RC.ROOT / RC.LATEST_DIR
    assert r.uploads[0] == [directory / "verdicts.tsv", directory / RC.VT.INSTALL_TABLE,
                            *(directory / RC.VT.column_table(c) for c in RC.VT.device_columns_in(directory))]
    assert r.gated == [True]
    assert order == [("dispatch", 1)]


def test_testpypi_is_a_rehearsal_and_never_a_step_of_the_path_to_pypi(tmp_path, monkeypatch):
    """(lane w506; Andrew, 2026-12-19) On that day TestPyPI's own 100 MiB limit refused two wheels inside the path to
    PyPI and held the release. `--publish pypi` dispatches PyPI only; `--publish testpypi` records whatever TestPyPI
    answers and is done: a refusal there fails nothing."""
    r = _publish_ready(tmp_path, monkeypatch, "pypi")
    targets = []
    r.gh_run = lambda workflow, inputs, log: targets.append((workflow, inputs["publish"], inputs["manifest_sha256"])) or "1"
    assert "published to pypi (run 1)" in r.step_publish()
    assert targets == [("release-provenance.yml", "pypi", "m" * 64)] and "testpypi" not in r.state
    t = _publish_ready(tmp_path, monkeypatch, "testpypi")

    def refused(workflow, inputs, log):
        raise RC.Failed("release-provenance.yml run 9 did not pass: 400 Bad Request")
    t.gh_run = refused
    line = t.step_publish()
    assert line.startswith("TestPyPI rehearsal:") and "400 Bad Request" in line and "holds nothing back" in line
    assert "400 Bad Request" in t.state["testpypi"]["result"]


def test_a_sealed_candidate_is_published_again_without_any_gate(tmp_path, monkeypatch):
    """(lane w506) "A distribution failure must never invalidate successful product verification": once the candidate
    is sealed, a rerun of the publish step hashes the seal again and goes to the channel; no gate, no ledger, no
    step's record is asked again, so a channel is retried as often as it takes."""
    r = _publish_ready(tmp_path, monkeypatch, "pypi")
    r.state["steps"].pop("gate-amd")                 # even with a step's record gone: the seal is what counts
    r.sealed = lambda: True
    r.seal_problems = lambda: []
    r.ledger = lambda: (_ for _ in ()).throw(AssertionError("no ledger after the seal"))
    sent = []
    r.gh_run = lambda workflow, inputs, log: sent.append(inputs["publish"]) or "5"
    assert "published to pypi (run 5)" in r.step_publish()
    assert r.gated == [] and r.uploads == [] and sent == ["pypi"]
    r.seal_problems = lambda: ["mojolearn-0.9.2-py3-none-any.whl is aaaaaaaaaaaa, the manifest's is bbbbbbbbbbbb"]
    with pytest.raises(RC.Failed, match="is not what was sealed"):
        r.step_publish()
    assert sent == ["pypi"]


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


# ---------------------------------------------------------------- THE RUST CRATES on crates.io (docs/release/RUST.md)
def _crates_ready(tmp_path, monkeypatch, crates=True, token="token-value", version=VERSION, published=True,
                  cargo_config=None):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    r = RC.Release(argparse.Namespace(version=version, modes="", macos_libs="", publish="pypi", only="", redo="",
                                      plan=False, refreeze=False, crates=crates))
    r.state["commit"] = COMMIT
    if published:
        r.state["steps"]["published"] = dict(status="done", line="fixture", publish="pypi")
    if token:
        monkeypatch.setenv("CARGO_REGISTRY_TOKEN", token)
    else:
        monkeypatch.delenv("CARGO_REGISTRY_TOKEN", raising=False)
    # cargo's home is an empty directory of the test, never the machine's (its Keychain provider, its credentials)
    cargo_home = tmp_path / "cargo-home"
    cargo_home.mkdir(exist_ok=True)
    monkeypatch.setenv("CARGO_HOME", str(cargo_home))
    monkeypatch.delenv("CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS", raising=False)
    if cargo_config is not None:
        (cargo_home / "config.toml").write_text(cargo_config)
    monkeypatch.setattr(RC.shutil, "which", lambda name: "/usr/bin/" + name)
    r.calls, r.answers = [], {}
    monkeypatch.setattr(RC, "git", lambda *a, **kw: r.calls.append(("git",) + a) or "")

    def fake_run(cmd, log, env=None, check=True, cwd=None):
        r.calls.append(tuple(cmd) + (cwd,))
        log.parent.mkdir(parents=True, exist_ok=True)
        rc, text = r.answers.get(cmd[3], (0, "Uploaded %s\n" % cmd[3]))
        log.write_text(text)
        return rc
    monkeypatch.setattr(RC, "run", fake_run)
    r.crates_index_lists = lambda crate, v: r.calls.append(("index", crate, v)) or True
    return r


def test_the_crates_are_published_sys_first_then_after_the_index_lists_it_from_the_frozen_commit(tmp_path, monkeypatch):
    r = _crates_ready(tmp_path, monkeypatch, version="0.9.2rc1")
    line = r.step_crates()
    tree = r.rel / "crates-tree"
    cargo = [c for c in r.calls if c[0] == "cargo"]
    # mojolearn-sys, then the index read for its version (Cargo's semver form), then mojolearn; unverified (the install
    # check packed and built them), from the worktree of the frozen commit, which is removed after
    assert cargo == [("cargo", "publish", "-p", "mojolearn-sys", "--no-verify", tree / "rust"),
                     ("cargo", "publish", "-p", "mojolearn", "--no-verify", tree / "rust")]
    order = [c[:3] if c[0] == "index" else c[:4] for c in r.calls if c[0] in ("index", "cargo")]
    assert order == [("cargo", "publish", "-p", "mojolearn-sys"), ("index", "mojolearn-sys", "0.9.2-rc.1"),
                     ("cargo", "publish", "-p", "mojolearn")]
    assert ("git", "worktree", "add", "--detach", str(tree), COMMIT) in r.calls
    assert r.calls[-1] == ("git", "worktree", "remove", "--force", str(tree))
    assert r.state["crates"]["published"] == list(RC.CRATES) and "0.9.2-rc.1" in line
    # the token is cargo's to read: it is written nowhere (the state, the logs)
    assert "token-value" not in json.dumps(r.state)
    assert all("token-value" not in p.read_text() for p in (r.rel / "logs").glob("crates-*.log"))


@pytest.mark.parametrize("kw,raises,named", [
    (dict(crates=False), None, "skipped (no --crates"),
    (dict(token=""), RC.Owed, "no crates.io credential for cargo"),
    # a provider list of cargo:token alone, with no credentials file, is still no credential
    (dict(token="", cargo_config='[registry]\nglobal-credential-providers = ["cargo:token"]\n'), RC.Owed,
     "no crates.io credential for cargo"),
    (dict(published=False), RC.Owed, "after the PyPI publication"),
])
def test_the_crates_need_the_flag_the_token_and_the_pypi_publication(tmp_path, monkeypatch, kw, raises, named):
    r = _crates_ready(tmp_path, monkeypatch, **kw)
    if raises:
        with pytest.raises(raises, match=named):
            r.step_crates()
    else:
        assert r.step_crates().startswith(named)
    # nothing external: no worktree, no cargo, no index read
    assert r.calls == []


def test_a_crates_run_resumes_and_takes_a_version_crates_io_already_has(tmp_path, monkeypatch):
    r = _crates_ready(tmp_path, monkeypatch)
    # the index lists mojolearn-sys only (mojolearn's failed upload never reached crates.io)
    r.crates_index_lists = lambda crate, v: r.calls.append(("index", crate, v)) or crate == "mojolearn-sys"
    # mojolearn-sys was uploaded by a run that stopped before recording it: cargo says so, and it is recorded
    r.answers["mojolearn-sys"] = (101, "error: crate mojolearn-sys@0.9.2 already exists on crates.io index\n")
    # an "already exists" that is not crates.io's (a file) is a failure like any other
    r.answers["mojolearn"] = (101, "error: failed to publish: target/package/tmp: File exists (already exists)\n")
    with pytest.raises(RC.Failed, match="cargo publish -p mojolearn failed"):
        r.step_crates()
    assert r.state["crates"]["published"] == ["mojolearn-sys"]
    r.calls.clear()
    r.answers.pop("mojolearn")
    r.step_crates()
    assert [c[3] for c in r.calls if c[0] == "cargo"] == ["mojolearn"]
    assert r.state["crates"]["published"] == list(RC.CRATES)


def test_a_crates_upload_whose_answer_was_lost_is_published_when_the_index_lists_it(tmp_path, monkeypatch):
    r = _crates_ready(tmp_path, monkeypatch)
    # cargo lost the connection after crates.io took the upload: the index lists the version, so it is recorded
    r.answers["mojolearn-sys"] = (101, "error: failed to publish to registry at https://crates.io: timed out\n")
    r.step_crates()
    assert ("index", "mojolearn-sys", "0.9.2") in r.calls
    assert r.state["crates"]["published"] == list(RC.CRATES)


def test_a_skipped_crates_step_runs_when_a_later_run_asks_for_the_crates(tmp_path, monkeypatch):
    r = _crates_ready(tmp_path, monkeypatch, crates=False)
    r.args.only = "crates"
    r.go()
    assert r.state["steps"]["crates"]["line"].startswith("skipped (no --crates")
    r.args.crates = True
    r.go()
    assert r.state["steps"]["crates"]["status"] == "done" and r.state["crates"]["published"] == list(RC.CRATES)
    r.calls.clear()
    r.go()   # published: done for every later run
    assert r.calls == []


def test_the_crates_come_after_the_pypi_publication_and_a_measurement_build_never_reaches_them():
    assert RC.STEPS.index("published") < RC.STEPS.index("crates") < RC.STEPS.index("record")
    assert RC.CRATES == ("mojolearn-sys", "mojolearn")


# ---------------------------------------------------------------- THE RELEASE GATE (lane w11-release-gate, 2026-12-12)
# (replaces the native-checks step's tests: tools/release_native_checks.py, the GitHub runners' native checks only, is
# deleted; the release is gated on THE EVIDENCE TABLE of the commit, tools/ops/verdict_table.py release_gate)
def test_publish_refuses_on_a_failing_release_gate_over_every_column(tmp_path, monkeypatch):
    r = _publish_ready(tmp_path, monkeypatch, "pypi")
    sums = put(r.dist("linux") / "SHA256SUMS", "%s  mojolearn_core-%s.whl\n" % ("a" * 64, VERSION))
    mac = put(r.dist("macos") / "SHA256SUMS", "%s  mojolearn_core-%s-macosx.whl\n" % ("c" * 64, VERSION))
    native = put(r.rel / "NATIVE-SHA256SUMS", "%s  mojolearn-%s-manylinux_2_35_x86_64.tar.gz\n" % ("b" * 64, VERSION))
    seen, calls = [], []
    monkeypatch.setattr(RC.VT, "release_gate",
                        lambda repo, sha, columns, install=False, brew=None, native="", devices=False:
                        seen.append((sha, columns, install, brew, native, devices))
                        or (False, ["install go: no verdict in the install table"]))
    r.gh_run = lambda *a, **kw: calls.append(a)
    with pytest.raises(RC.Failed, match="release gate blocks publication .*install go: no verdict"):
        r.step_publish()
    # every device column, the install rows OF THESE WHEELS (the digest of dist/linux/SHA256SUMS), the brew row OF THE
    # macOS WHEEL (the digest of dist/macos/SHA256SUMS) and the MATLAB toolbox's row OF THESE NATIVE ARCHIVES (the
    # digest of the candidate's NATIVE-SHA256SUMS), and the device tables' release-check rows (devices); nothing
    # dispatched
    assert seen == [(COMMIT, tuple(RC.COLUMNS), RC.sha256(sums), RC.sha256(mac), RC.sha256(native), True)]
    assert calls == []


def _tier_repo(root):
    """A checkout with one core-compiled check and one linked suite of the CPU column (the gate's expected list) and
    one library unit (its verify row)."""
    for rel in ("src/checks/native_tests/ta.mojo", "tests/native/tl.mojo"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu\n")
    put(root / "tools/ops/capi_units.json", {"units": [{"unit": "core"}]})
    return root


def _tier_run(dest, commit=COMMIT, replay="green", tl_rc=0):
    """A fetched release job's verdict-table/ as the box leaves it (lane w26-evidence): the keys of every row at the
    commit and the box's table after the job's update (ta and the verify unit carried from an earlier sha, the rest run
    here). Its one adapter row is the C program's replay (check_tiers.ADAPTERS; 2026-12-14: no per-language end-to-end
    row)."""
    ev = dest / "res" / "verdict-table"
    keys = [("native", "ta", "k-ta", ""), ("native", "tl", "k-tl", ""), ("verify", "cpu/core", "k-core", "")]
    keys += [("adapter", a, "k-" + a, "") for a in RC.CT.ADAPTERS]
    RC.VT.write_keys(ev / "keys.tsv", commit, "release", keys)

    def row(kind, name, verdict, sha=commit, detail=""):
        return dict(kind=kind, name=name, verdict=verdict, key="k-" + name.split("/")[-1], ran_sha=sha,
                    ran_date="2026-12-12", job="cpuchk-t1", seconds="3", log="", detail=detail)
    rows = {("native", "ta"): row("native", "ta", "passed", "b" * 40),
            ("native", "tl"): row("native", "tl", "passed" if tl_rc == 0 else "failed", detail="FAIL [ 0.1 ] test_x"),
            ("verify", "cpu/core"): row("verify", "cpu/core", "passed", "b" * 40, "12 lanes: 11 matched")}
    for a in RC.CT.ADAPTERS:
        rows[("adapter", a)] = row("adapter", a, "failed" if a == "c" and replay == "red" else "passed",
                                   detail="(3s; cases all)")
    RC.VT.write_table(ev / "table", rows, sha=commit, job="cpuchk-t1")
    return ev


_BLOBS = {"python_capi/mojolearn/__init__.py": "1" * 40, "go/mojolearn/mojolearn.go": "2" * 40,
          "src/capi/tests/stand_in/stand_in.mojo": "3" * 40}


def _freezing(tmp_path, monkeypatch, summary_rcs, forms_red="", sabotage_rows=True, **run_kw):
    """A Release at the freeze over a tmp checkout (ROOT) whose box answers SUMMARY_RCS in turn and whose laptop forms
    run (tools/ops/adapter_forms.sh) leaves every language green but FORMS_RED. The checkout's files at COMMIT are
    _BLOBS (the forms keys), on disk too (worktree_blobs: the deliberate-mistake rows' keys). The deliberate-mistake
    check (tools/ops/stand_in_sabotage.py) writes its rows as the tool does (verdict_table.write_sabotage: every
    language caught, keyed by the files on disk) unless SABOTAGE_ROWS is False (rc 0 and no row: a broken tool)."""
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    monkeypatch.setattr(RC, "ROOT", _tier_repo(tmp_path / "repo"))
    monkeypatch.setattr(RC, "git", lambda *a, check=True: {"status": "", "rev-parse": COMMIT,
                                                            "branch": "origin/lane"}.get(a[0], ""))
    # the forms rows are keyed by the commit's files and written from a clean checkout of it (verdict_table.write_forms;
    # the checkout's HEAD is COMMIT)
    monkeypatch.setattr(RC.VT, "tree_blobs",
                        lambda repo, sha="HEAD": dict(_BLOBS) if sha in ("HEAD", COMMIT) else {})
    monkeypatch.setattr(RC.VT, "worktree_blobs", lambda repo: dict(_BLOBS))
    monkeypatch.setattr(RC.CT, "git", lambda repo, *a: {"rev-parse": COMMIT + "\n"}.get(a[0], ""))
    calls = []

    def run(cmd, log, env=None, check=True, cwd=None):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        log.parent.mkdir(parents=True, exist_ok=True)
        if cmd[:2] == ["bash", "tools/ops/adapter_forms.sh"]:
            out = Path(env["ADAPTER_FORMS_DIR"])
            assert out == RC.ROOT / "build/adapter_forms"
            for a in RC.CT.FORMS_ADAPTERS:
                for part, text in (("rc", "1" if a == forms_red else "0"), ("seconds", "2"),
                                   ("logs", "%s: forms green\n" % a)):
                    path = out / part / (a + ".log" if part == "logs" else a)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text)
            log.write_text("forms\n")
            return 1 if forms_red else 0
        if cmd[:2] == ["python3", "tools/ops/stand_in_sabotage.py"]:
            # the deliberate-mistake check beside the forms (release_sabotage): every mistake caught, its rows written
            # at HEAD over the files as on disk, as the tool writes them
            if sabotage_rows:
                blobs = RC.VT.worktree_blobs(RC.ROOT)
                RC.VT.write_sabotage(RC.ROOT, {a: (True, RC.VT.sabotage_key(blobs, a), 60,
                                                   "build/stand_in_sabotage/" + a) for a in RC.CT.FORMS_ADAPTERS})
            log.write_text("stand_in_sabotage: every kind of every language applied and caught\n")
            return 0
        if "check" in cmd:
            assert cmd[-2:] == [COMMIT, "release"] and env.get("MOJOLEARN_ORCHESTRATOR") == "1"
            log.write_text("queued cpc1-0042 on cpc1: %s all tier release; results tag cpuchk-t1 (tools/box_persist.py "
                           "fetch --tag cpuchk-t1); decide on: tools/cpu_central.sh summary cpc1-0042\n" % COMMIT[:10])
            return 0
        if "summary" in cmd:
            log.write_text("RESULT cpc1-0042\n")
            return summary_rcs.pop(0)
        if "fetch" in cmd:
            _tier_run(Path(cmd[cmd.index("--dest") + 1]), **run_kw)
            return 0
        raise AssertionError(cmd)
    monkeypatch.setattr(RC, "run", run)
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                      plan=False, refreeze=False))
    return r, calls


def test_the_freeze_submits_the_release_run_once_then_reads_writes_and_gates_it(tmp_path, monkeypatch):
    r, calls = _freezing(tmp_path, monkeypatch, [2, 0])
    with pytest.raises(RC.Owed, match="no release run record of cccccccccccc .*submitted as cpc1-0042"):
        r.step_freeze_commit()
    assert r.commit is None and r.state["release_tier"]["job"] == "cpc1-0042"   # not frozen
    with pytest.raises(RC.Owed, match="still running"):
        r.step_freeze_commit()
    assert sum("check" in c for c in calls) == 1                               # submitted once
    assert "frozen at %s" % COMMIT in r.step_freeze_commit() and r.commit == COMMIT
    table = (RC.ROOT / "docs/tests/latest/verdicts.tsv").read_text()
    assert table.startswith("# %s sha %s tier release" % (RC.VT.FORMAT, COMMIT))
    # a row proven at an earlier sha with the same key is carried with that sha (lane w26-evidence)
    assert "native\tta\tpassed\tk-ta\t" + "b" * 40 in table and "verify\tcpu/core\tpassed" in table
    assert "native\ttl\tpassed\tk-tl\t" + COMMIT in table
    # the one adapter row is the C program's replay; no per-language end-to-end row
    assert "adapter\tc\tpassed" in table and "adapter\tgo\t" not in table
    # THE FORMS ROWS: the laptop's forms run, once, at the frozen commit; the CPU column's write kept its table
    forms = [c for c in calls if c[:2] == ["bash", "tools/ops/adapter_forms.sh"]]
    assert len(forms) == 1 and calls.index(forms[0]) < [i for i, c in enumerate(calls) if "check" in c][0]
    fhead, frows = RC.VT.read_table(RC.ROOT / "docs/tests/latest", RC.VT.FORMS_TABLE)
    assert fhead["sha"] == COMMIT and sorted(n for k, n in frows if k == "forms") == sorted(RC.CT.FORMS_ADAPTERS)
    # THE DELIBERATE-MISTAKE CHECK (release_sabotage): executed ONCE per freeze, right after the forms run of the first
    # call and before the box run is submitted (a mistake not caught would fail the freeze); the two polls of the
    # pending release run that follow find its rows passed at this commit and key and execute it no more (before
    # 2026-12-15 every call executed it: 3 here)
    sabotage = ["python3", "tools/ops/stand_in_sabotage.py", "--out", str(RC.ROOT / "build" / "stand_in_sabotage")]
    assert calls.index(sabotage) == calls.index(forms[0]) + 1
    assert calls.index(sabotage) < [i for i, c in enumerate(calls) if "check" in c][0]
    assert sum(c == sabotage for c in calls) == 1
    assert RC.VT.sabotage_gate(RC.ROOT, COMMIT) == []
    srows = RC.VT.read_table(RC.ROOT / "docs/tests/latest", RC.VT.FORMS_TABLE)[1]
    assert sorted(n for k, n in srows if k == RC.VT.SABOTAGE_KIND) == sorted(RC.CT.FORMS_ADAPTERS)
    # a later freeze of the same commit reads the records: nothing submitted, fetched, summarized or run again, the
    # deliberate-mistake check included
    n = len(calls)
    r.state.pop("commit")
    r.step_freeze_commit()
    assert calls[n:] == []


def test_the_deliberate_mistake_check_runs_again_only_when_its_rows_are_not_of_this_commit_and_key(tmp_path,
                                                                                                  monkeypatch):
    """Once per freeze (release_sabotage, verdict_table.sabotage_gate): executed again when an adapter's file changed
    (its key moved), when a row is red (never taken), when the rows are of another commit (a refreeze), and a run that
    exits 0 without writing every language's row FAILS the freeze by name."""
    r, calls = _freezing(tmp_path, monkeypatch, [0])
    sabotage = ["python3", "tools/ops/stand_in_sabotage.py", "--out", str(RC.ROOT / "build" / "stand_in_sabotage")]
    logs = r.dir / "logs"
    r.release_sabotage(COMMIT, logs)
    r.release_sabotage(COMMIT, logs)
    assert sum(c == sabotage for c in calls) == 1
    # (1) an adapter's file changed on disk: its key moved
    changed = dict(_BLOBS, **{"go/mojolearn/mojolearn.go": "4" * 40})
    monkeypatch.setattr(RC.VT, "worktree_blobs", lambda repo: dict(changed))
    assert RC.VT.sabotage_gate(RC.ROOT, COMMIT) == ["sabotage go: stale (its inputs changed since it was executed)"]
    r.release_sabotage(COMMIT, logs)
    assert sum(c == sabotage for c in calls) == 2 and RC.VT.sabotage_gate(RC.ROOT, COMMIT) == []
    # (2) a red row is never taken
    latest = RC.ROOT / "docs/tests/latest"
    head, rows = RC.VT.read_table(latest, RC.VT.FORMS_TABLE)
    rows[(RC.VT.SABOTAGE_KIND, "lean")] = dict(rows[(RC.VT.SABOTAGE_KIND, "lean")], verdict="failed")
    RC.VT.write_table(latest, rows, RC.VT.FORMS_TABLE, sha=COMMIT, column="forms")
    assert RC.VT.sabotage_gate(RC.ROOT, COMMIT) == ["sabotage lean: failed"]
    r.release_sabotage(COMMIT, logs)
    assert sum(c == sabotage for c in calls) == 3
    # (3) rows of another commit (the freeze of a refreeze's new commit)
    assert all("not " + "e" * 10 in p for p in RC.VT.sabotage_gate(RC.ROOT, "e" * 40))
    assert len(RC.VT.sabotage_gate(RC.ROOT, "e" * 40)) == len(RC.CT.FORMS_ADAPTERS)
    # ... is executed again (never skipped): here the check writes its rows at the checkout's HEAD (COMMIT), not at the
    # asked commit, so the freeze FAILS by name after the run rather than take rows of another commit
    with pytest.raises(RC.Failed, match="deliberate-mistake rows of eeeeeeeeeeee after the check"):
        r.release_sabotage("e" * 40, logs)
    assert sum(c == sabotage for c in calls) == 4


def _install_run(dest, artifacts, red="", commit=COMMIT):
    """A fetched release build's install-checks/ as tools/ops/install_checks.sh leaves it: rc/, seconds/, logs/,
    detail/ of every language (RED: rc 1, its toolchain missing, named in SUMMARY.md), artifacts.sha256, commit (the
    checkout the box ran). Brew is not on that machine: its rc word `elsewhere`, its line "not on this machine" (THE
    BREW ROW is the Mac's, release_brew)."""
    run = dest / "res" / "install-checks"
    lines = []
    for a in RC.CT.FORMS_ADAPTERS:
        for part, text in (("rc", "1" if a == red else "0"), ("seconds", "40"),
                           ("logs", "INSTALL_CHECK rows 6\n"), ("detail", "version %s, schema hash 7, vendor cpu; "
                                                                "column device=cpu; 6 rows predicted (40s)" % VERSION)):
            path = run / part / (a + ".log" if part == "logs" else a)
            path.parent.mkdir(parents=True, exist_ok=True)
            if not (part == "detail" and a == red):
                path.write_text(text + "\n")
        lines.append("- %s: %s" % (a, "red: rc 1: INSTALL_CHECK error: toolchain missing: cargo (logs/%s.log)" % a
                                   if a == red else "green"))
    put(run / "rc" / RC.VT.BREW, "elsewhere\n")
    put(run / "logs" / (RC.VT.BREW + ".log"), "INSTALL_CHECK not on this machine: brew's row is the macOS release leg's\n")
    lines.append("- brew: not on this machine: brew's row is the macOS release leg's")
    put(run / "SUMMARY.md", "# install checks\n\nlanguages: 10 green: 9 red: 0 not on this machine: 1\nresult: x\n\n"
        + "\n".join(lines) + "\n")
    put(run / "artifacts.sha256", artifacts + "\n")
    put(run / "commit", commit + "\n")
    return dest


def test_build_linux_writes_the_install_rows_of_the_frozen_commit_and_its_wheels(tmp_path, monkeypatch):
    """THE INSTALL ROWS (release_installs): the release build's install checks become one row per language at the
    frozen commit, keyed by the wheels they installed; the publish gate refuses (1) a missing row by name, (2) a red
    row, (3) a row of another commit, (4) rows of other wheels; build-linux FAILS (5) on a red language, by name, with
    the job summary's reason, writing nothing, (6) on install checks of other wheels than the release's, (7) when
    the job left none and (8) on install checks the box ran at another commit."""
    r, _calls = _freezing(tmp_path, monkeypatch, [0])
    r.state["commit"] = COMMIT
    sums = put(r.dist("linux") / "SHA256SUMS", "%s  mojolearn_core-%s.whl\n" % ("a" * 64, VERSION))
    digest = RC.sha256(sums)
    assert r.linux_artifacts() == digest
    line = r.release_installs("cpc1-1", _install_run(tmp_path / "green", digest))
    assert "every language's install check green" in line
    latest = RC.ROOT / "docs/tests/latest"
    head, rows = RC.VT.read_table(latest, RC.VT.INSTALL_TABLE)
    assert head["sha"] == COMMIT and sorted(n for _, n in rows) == sorted(RC.CT.FORMS_ADAPTERS)   # no brew row here
    assert rows[("install", "go")]["detail"].startswith("version %s, schema hash 7" % VERSION)
    assert rows[("install", "go")]["ran_sha"] == COMMIT and rows[("install", "go")]["job"] == "cpc1-1"
    assert RC.VT.install_gate(RC.ROOT, COMMIT, digest) == []
    keep = dict(rows)
    rows.pop(("install", "julia"))                                                                        # (1)
    RC.VT.write_table(latest, rows, RC.VT.INSTALL_TABLE, sha=COMMIT, column="install")
    assert RC.VT.install_gate(RC.ROOT, COMMIT, digest) == ["install julia: no verdict in the install table"]
    rows = {**keep, ("install", "r"): dict(keep[("install", "r")], verdict="failed")}                     # (2)
    RC.VT.write_table(latest, rows, RC.VT.INSTALL_TABLE, sha=COMMIT, column="install")
    assert RC.VT.install_gate(RC.ROOT, COMMIT, digest) == ["install r: failed"]
    RC.VT.write_table(latest, keep, RC.VT.INSTALL_TABLE, sha=COMMIT, column="install")
    other = RC.VT.install_gate(RC.ROOT, "e" * 40, digest)                                                 # (3)
    assert len(other) == len(RC.CT.FORMS_ADAPTERS) and all("not the release's eeeeeeeeee" in p for p in other)
    wheels = RC.VT.install_gate(RC.ROOT, COMMIT, "f" * 64)                                                # (4)
    assert len(wheels) == len(RC.CT.FORMS_ADAPTERS) and all("not the release's ffffffffffff" in p for p in wheels)
    assert RC.VT.install_gate(RC.ROOT, COMMIT, "")[0].startswith("install: the release's artifacts are not named")
    (latest / RC.VT.INSTALL_TABLE).unlink()                                                               # (5)
    with pytest.raises(RC.Failed, match=r"install checks of cpc1-1 .*install rust: rc 1 \| - rust: red: rc 1: "
                                        r"INSTALL_CHECK error: toolchain missing: cargo"):
        r.release_installs("cpc1-1", _install_run(tmp_path / "red", digest, red="rust"))
    assert not (latest / RC.VT.INSTALL_TABLE).exists()
    with pytest.raises(RC.Failed, match="installed other wheels"):                                        # (6)
        r.release_installs("cpc1-1", _install_run(tmp_path / "other", "f" * 64))
    with pytest.raises(RC.Failed, match="left no install checks"):                                        # (7)
        r.release_installs("cpc1-1", tmp_path / "none")
    with pytest.raises(RC.Failed, match=r"ran at eeeeeeeeeeee, not the checkout's %s" % COMMIT[:12]):     # (8)
        r.release_installs("cpc1-1", _install_run(tmp_path / "commit", digest, commit="e" * 40))
    assert not (latest / RC.VT.INSTALL_TABLE).exists()


def test_smoke_macos_writes_the_brew_row_of_the_frozen_commit_and_the_macos_wheel(tmp_path, monkeypatch):
    """THE BREW ROW (release_brew, on the Mac): (1) refused without the macOS wheel and its native archive; (2) the
    brew install check runs once over dist/macos and native/macos and becomes the brew row at the frozen commit, keyed
    by the macOS wheel, beside the languages' rows (both kept); (3) the publish gate wants it of the macOS wheel and
    refuses it unnamed; (4) a red brew FAILS the step with its SUMMARY line and writes nothing."""
    r, _calls = _freezing(tmp_path, monkeypatch, [0])
    r.state["commit"] = COMMIT
    with pytest.raises(RC.Failed, match="needs the macOS wheel and its native archive"):                  # (1)
        r.release_brew()
    linux = RC.sha256(put(r.dist("linux") / "SHA256SUMS", "%s  mojolearn_core-%s.whl\n" % ("a" * 64, VERSION)))
    r.release_installs("cpc1-1", _install_run(tmp_path / "green", linux))
    mac = RC.sha256(put(r.dist("macos") / "SHA256SUMS", "%s  mojolearn-%s.whl\n" % ("b" * 64, VERSION)))
    put(r.native("macos") / "NATIVE-SHA256SUMS", "%s  mojolearn-%s-macosx_15_0_arm64.tar.gz\n" % ("c" * 64, VERSION))
    assert r.macos_artifacts() == mac
    seen, red = [], []

    def run(cmd, log, env=None, check=True, cwd=None):
        seen.append(([str(c) for c in cmd], env))
        d = Path(env["MOJOLEARN_RESULTS_DIR"])
        put(d / "rc" / "brew", ("1" if red else "0") + "\n")
        put(d / "seconds" / "brew", "30\n")
        put(d / "logs" / "brew.log", "INSTALL_CHECK brew passed version %s\n" % VERSION)
        if not red:
            put(d / "detail" / "brew", "version %s; brew install and brew test of the formula\n" % VERSION)
        put(d / "SUMMARY.md", "# install checks\n\nlanguages: 1 green: %d red: %d not on this machine: 0\nresult: %s\n\n"
            "- brew: %s\n" % ((0, 1, "red: 1 language(s)", "red: rc 1: brew test failed") if red
                              else (1, 0, "green", "green")))
        put(d / "artifacts.sha256", mac + "\n")
        put(d / "commit", COMMIT + "\n")
        return 1 if red else 0
    monkeypatch.setattr(RC, "run", run)
    assert "brew install check green" in r.release_brew()                                                # (2)
    cmd, env = seen[0]
    assert cmd == ["bash", "tools/ops/install_checks.sh", "brew"]
    assert env["INSTALL_DIST"] == str(r.dist("macos")) and env["INSTALL_NATIVE"] == str(r.native("macos"))
    latest = RC.ROOT / "docs/tests/latest"
    _head, rows = RC.VT.read_table(latest, RC.VT.INSTALL_TABLE)
    assert rows[(RC.VT.BREW_KIND, RC.VT.BREW)]["ran_sha"] == COMMIT and ("install", "go") in rows
    assert RC.VT.install_gate(RC.ROOT, COMMIT, linux, brew=mac) == []                                    # (3)
    assert RC.VT.install_gate(RC.ROOT, COMMIT, linux) == []          # build-linux's check: the languages only
    assert RC.VT.install_gate(RC.ROOT, COMMIT, linux, brew="f" * 64) == [
        "install brew: stale (its inputs or the wheels it installed are not the release's ffffffffffff)"]
    assert RC.VT.install_gate(RC.ROOT, COMMIT, linux, brew="")[0].startswith(
        "install brew: the macOS release's artifacts are not named")
    r.release_installs("cpc1-1", _install_run(tmp_path / "again", linux))   # the languages' write keeps the brew row
    assert (RC.VT.BREW_KIND, RC.VT.BREW) in RC.VT.read_table(latest, RC.VT.INSTALL_TABLE)[1]
    # (lane w506) the passed row of these very wheels is carried: brew is not run a second time for them
    runs = len(seen)
    assert "is in the evidence table" in r.release_brew() and len(seen) == runs
    red.append(1)                                                                                       # (4)
    r.args.redo = "smoke-macos"                                   # asked for again by name: it runs, and it is red
    with pytest.raises(RC.Failed, match=r"exited 1: result: red: 1 language\(s\) \| - brew: red: rc 1: brew test failed"):
        r.release_brew()


def test_the_native_archives_go_from_the_build_to_the_candidate_with_the_formula(tmp_path, monkeypatch):
    """THE NATIVE ARCHIVES (2026-12-15; docs/release/HOMEBREW.md): build-linux keeps the job's native/ archives (1)
    refused when the job left none, (2) every archive checked against NATIVE-SHA256SUMS, (3) refused without a core
    archive; the candidate's assets (4) owed until both platforms have theirs, (5) one NATIVE-SHA256SUMS over both and
    the Homebrew formula written for the candidate's download URL."""
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                      plan=False, refreeze=False))
    r.state["commit"] = COMMIT
    dest = tmp_path / "fetched"
    with pytest.raises(RC.Failed, match="left no native archives"):                                     # (1)
        r.release_native("cpc1-1", dest)
    native = dest / "res" / "native"

    def sums(d, *paths):
        put(d / "NATIVE-SHA256SUMS", "".join("%s  %s\n" % (RC.sha256(p), p.name) for p in paths))

    nv = put(native / ("mojolearn-nvidia-%s-manylinux_2_35_x86_64.tar.gz" % VERSION), "nvidia")
    sums(native, nv)
    with pytest.raises(RC.Failed, match="names no core archive"):                                       # (3)
        r.release_native("cpc1-1", dest)
    core = put(native / ("mojolearn-%s-manylinux_2_35_x86_64.tar.gz" % VERSION), "core")
    sums(native, core, nv)
    assert "2 Linux native archives" in r.release_native("cpc1-1", dest)
    assert sorted(p.name for p in r.native("linux").iterdir()) == sorted([core.name, nv.name, "NATIVE-SHA256SUMS"])
    core.write_text("other bytes")                                                                      # (2)
    with pytest.raises(RC.Failed, match="does not match its NATIVE-SHA256SUMS"):
        r.release_native("cpc1-1", dest)
    core.write_text("core")
    r.release_native("cpc1-1", dest)
    with pytest.raises(RC.Owed, match="the macos native archives are not made yet"):                   # (4)
        r.native_assets()
    mac = put(r.native("macos") / ("mojolearn-%s-macosx_15_0_arm64.tar.gz" % VERSION), "mac")
    sums(r.native("macos"), mac)
    logged = []

    def run(cmd, log, env=None, check=True, cwd=None):
        cmd = [str(c) for c in cmd]
        logged.append(cmd)
        assert cmd[1] == "tools/ops/native_archive.py" and cmd[2] == "formula"
        return native_archive.main(cmd[2:])
    monkeypatch.setattr(RC, "run", run)
    assets = r.native_assets()                                                                          # (5)
    assert [p.name for p in assets] == sorted([core.name, nv.name, mac.name]) + ["NATIVE-SHA256SUMS", "mojolearn.rb"]
    lines = (r.rel / "NATIVE-SHA256SUMS").read_text().splitlines()
    assert sorted(ln.split()[1] for ln in lines) == sorted([core.name, nv.name, mac.name])
    text = assets[-1].read_text()
    url = "https://github.com/%s/releases/download/%s/" % (RC.REPO, r.candidate_tag)
    assert 'url "%s%s"' % (url, core.name) in text and 'url "%s%s"' % (url, mac.name) in text
    assert 'sha256 "%s"' % RC.sha256(core) in text and 'sha256 "%s"' % RC.sha256(mac) in text
    assert nv.name not in text and 'version "%s"' % VERSION in text and "depends_on macos: :sequoia" in text


def test_the_release_build_runs_the_install_checks_once_over_its_packed_wheels():
    """The release's Linux build (CAPI_VERIFY=full) runs tools/ops/install_checks.sh once, after the wheels are packed,
    audited and smoked green, into install-checks/, pinned in the persisted bundle; a measurement build does not."""
    job = (RC.ROOT / "tools" / "ops" / "capi_release_build_job.sh").read_text()
    assert 'MOJOLEARN_RESULTS_DIR="$RES/install-checks" INSTALL_DIST="$RES/dist"' in job
    assert job.count("bash tools/ops/install_checks.sh") == 1
    assert '"${CAPI_VERIFY:-quick}" = full ] && echo 1 || echo 0' in job
    assert "'install-checks/rc/*'" in job and "'install-checks/artifacts.sha256'" in job
    # (2026-12-15) the native archives first, by the release's build only, and the install checks given them
    assert 'native_archive.py archive --wheels "$RES/dist" --out "$RES/native"' in job and 'INSTALL_NATIVE="$RES/native"' in job
    assert "'native/*'" in job and "native archives: $NATIVE_RESULT" in job
    script = (RC.ROOT / "tools" / "ops" / "install_checks.sh").read_text()
    for lang in RC.VT.INSTALL_UNITS:
        assert "unit_%s() {" % lang in script, lang
    assert "ALL=" + ",".join(RC.VT.INSTALL_UNITS) + "\n" in script
    for program in ("python_capi/install_check/install_check.py", "go/install_check/main.go",
                    "rust/install_check/main.rs", "cpp/install_check/install_check.cpp",
                    "julia/install_check/install_check.jl", "r/install_check/install_check.R",
                    "matlab/install_check/install_check.m", "lean/install_check/Main.lean",
                    "src/mojo_api/install_check/install_check.mojo"):
        assert (RC.ROOT / program).is_file() and program.split("/install_check/")[0] in script, program
    # (2026-12-15) the selector's program built beside its library and so shipped in the core wheel and archive; the Mojo
    # package made before the archives and given to them
    assert 'cc -O2 -DMOJOLEARN_SELECT_MAIN -o "$RES/libs/mojolearn_select" adapters/select/mojolearn_select.c' in job
    # the native command line built in the package step, before the pack that ships it
    assert job.index('cli_program.py build --out "$RES/command-line"') < job.index("capi_wheel.py pack --platform linux --libs")
    assert '--part "command-line=$RES/command-line/mojolearn"' in job and "--require command-line" in job
    macos = inspect_source(RC.Release.step_build_macos)
    assert macos.index('"tools/ops/cli_program.py"') < macos.index('"--part", "command-line=')
    assert '"--require", "command-line"' in inspect_source(RC.Release.step_audit)
    assert job.index('native_archive.py mojo --out "$RES/mojo-package"') < job.index("native_archive.py archive --wheels")
    assert '--mojo-package "$RES/mojo-package/mojo_api.mojoc"' in job


def test_the_cpp_and_mojo_install_checks_use_the_archive_alone():
    """(2026-12-15) C++ and Mojo without a checkout: the cpp unit builds a project outside the checkout with
    find_package(mojolearn <version>) and CMAKE_PREFIX_PATH at the unpacked core archive (no add_subdirectory, no
    MOJOLEARN_* variable) and checks CMake took the archive's package; the mojo unit builds the program copied out of
    the checkout with -I the archive's lib/mojo (no source of the checkout on the import path), the library the
    archive's lib/mojolearn_select names; the setup refuses an archive without a runnable lib/mojolearn_select."""
    script = (RC.ROOT / "tools" / "ops" / "install_checks.sh").read_text()

    def body(name):
        start = script.index("unit_%s() {" % name)
        return script[start:script.index("\n}\n", start)]

    cpp = body("cpp")
    assert "add_subdirectory" not in cpp and "find_package(mojolearn %s REQUIRED)" in cpp
    assert '-DCMAKE_PREFIX_PATH="$prefix"' in cpp and "mojolearn_DIR:PATH=" in cpp
    for var in ("MOJOLEARN_CAPI_DIR", "MOJOLEARN_LIB_DIR", "MOJOLEARN_RUNTIME_LIB_DIR", "MOJOLEARN_LIB_NAME",
                "CMAKE_PREFIX_PATH"):
        assert "-u %s" % var in cpp, var
    # a program linked with the Metal library is started once more over libraries whose start check refuses Metal: the
    # same work on the CPU library beside it, one message
    assert 'DYLD_LIBRARY_PATH="$refused" "$W/cpp/build/install_check"' in cpp and '"vendor": *"cpu"' in cpp
    assert "cannot run here: .*the install check refuses Metal" in cpp
    said = (RC.ROOT / "src" / "core" / "column_metal_rule.mojo").read_text()
    assert '"mojolearn: the Metal library this program is linked with cannot run here: "' in said
    mojo = body("mojo")
    assert '-I "$LIB/mojo"' in mojo and '"$TREE/src"' not in mojo and "-I src" not in mojo
    # the program is the run's one (PROG), and a run that names none, as every release run, takes the install check
    assert 'cp "$TREE/src/mojo_api/$PROG/$PROG.mojo" "$W/mojo/"' in mojo
    assert "\nPROG=${INSTALL_PROGRAM:-install_check}\n" in script
    assert (RC.ROOT / "src" / "mojo_api" / "install_check" / "install_check.mojo").is_file()
    assert '"$LIB/mojolearn_select" "$LIB"' in mojo and '-Xlinker -l"$name"' in mojo
    assert '[ -x "$LIB/mojolearn_select" ] || setup_fail' in script


def _linked_run(dest, rows, result="green", lines=()):
    """A fetched gate job's install-linked/ as tools/ops/install_checks.sh leaves it under INSTALL_EXPECT_AUTO: rc/ of
    ROWS {row name: exit word} and SUMMARY.md with RESULT and its row LINES; beside it the job's own SUMMARY.md."""
    run = dest / "box-out" / "install-linked"
    (run / "rc").mkdir(parents=True)
    for name, word in rows.items():
        (run / "rc" / name).write_text("%s\n" % word)
    (run / "SUMMARY.md").write_text("# install checks\n\nlanguages: %d green: 0 red: 0\nresult: %s\n\n%s\n" % (
        len(rows), result, "\n".join(lines)))
    (dest / "box-out" / "SUMMARY.md").write_text("# core verify columns\n\nresult: green\n")
    return run


def test_the_gpu_gates_run_and_read_the_linked_languages_install_checks(tmp_path):
    """The gate steps ask the box job for the install checks of the languages that link the core when a program is
    built (CAPI_INSTALL_LINKED=1 -> tools/ops/capi_gpu_gate_job.sh -> install_checks.sh with INSTALL_EXPECT_AUTO), whose
    rows have their own names (<language>-<vendor>, and bound-hip on AMD) and never the Linux build's; the step reads
    them: missing checks, a red result (its red rows named) or a language with no green row is what is wrong."""
    import inspect
    # (the job's words are gate_env's: the gate and the rehearsal's dry submit both take them from it)
    assert '"CAPI_INSTALL_LINKED=1"' in inspect.getsource(RC.Release.gate_env)
    assert "self.gate_env(vendor, parts)" in inspect.getsource(RC.Release.gate)
    job = (RC.ROOT / "tools" / "ops" / "capi_gpu_gate_job.sh").read_text()
    assert 'INSTALL_EXPECT_AUTO="$CAPI_EXPECT_AUTO" INSTALL_DIST="$RES/linked/dist"' in job
    assert 'MOJOLEARN_RESULTS_DIR="$RES/%s"' % RC.LINKED_DIR in job
    assert 'bash tools/ops/install_checks.sh ) > "$RES/install-linked.log" 2>&1' in job
    script = (RC.ROOT / "tools" / "ops" / "install_checks.sh").read_text()
    assert "LINKED=%s " % ",".join(RC.LINKED_LANGUAGES) in script
    assert 'SUF="-$EXPECT_VENDOR"' in script and 'echo $? > "$RES/rc/$u$SUF"' in script
    # the bound row runs on AMD in every run of the install checks' own program, which the gate's job never replaces
    assert "BOUND_ROW=bound-hip\n" in script
    assert 'if [ "$EXPECT_VENDOR" = hip ] && [ "$LINKED_AMD" = 1 ] && [ "$PROG" = install_check ]; then' in script
    assert "\nPROG=${INSTALL_PROGRAM:-install_check}\n" in script and "INSTALL_PROGRAM" not in job
    # the one switch of the linked default on AMD, read by the install checks from the selector's source
    select = (RC.ROOT / "adapters" / "select" / "mojolearn_select.c").read_text()
    assert select.count("\n#define SEL_LINKED_AMD 1\n") + select.count("\n#define SEL_LINKED_AMD 0\n") == 1
    assert "s/^#define SEL_LINKED_AMD \\([01]\\)$/\\1/p" in script
    # no install-linked/ in the job's results
    (tmp_path / "none").mkdir()
    assert "did not run" in RC.Release.linked_installs(tmp_path / "none")
    # every row green: the four languages and the bound row
    green = {"go-hip": 0, "rust-hip": 0, "cpp-hip": 0, "mojo-hip": 0, "bound-hip": 0}
    _linked_run(tmp_path / "green", green)
    assert RC.Release.linked_installs(tmp_path / "green") == ""
    # the job's own SUMMARY.md is not the linked checks' (the step reads its result from the first)
    own = sorted(p for p in (tmp_path / "green").rglob("SUMMARY.md") if p.parent.name != RC.LINKED_DIR)
    assert [p.parent.name for p in own] == ["box-out"]
    # the bound row red: the result and the row's line
    _linked_run(tmp_path / "red", dict(green, **{"bound-hip": 3}), result="red: 1 language(s)",
                lines=["- bound-hip: red: THE BOUND IS NOT HONOURED: held 170000 MiB (logs/bound-hip.log)"])
    wrong = RC.Release.linked_installs(tmp_path / "red")
    assert wrong.startswith("red: 1 language(s)") and "THE BOUND IS NOT HONOURED" in wrong
    # a green result with a language's row missing (a run of fewer languages) is not accepted
    _linked_run(tmp_path / "short", {"go-cuda": 0, "rust-cuda": 0, "cpp-cuda": 0})
    assert "no green row of mojo" in RC.Release.linked_installs(tmp_path / "short")


def test_a_green_gates_linked_rows_are_written_and_a_column_taken_by_content_does_not_stand_for_them(tmp_path, monkeypatch):
    """tools/ops/verdict_table.py THE LINKED ROWS: the gate step writes a green job's install-linked/ as its vendor's
    install rows, refuses checks of other wheels, and runs the job when the rows are missing though every column was
    recorded for these bytes. The job keeps the two files the writer needs."""
    import inspect
    job = (RC.ROOT / "tools" / "ops" / "capi_gpu_gate_job.sh").read_text()
    assert "'install-linked/artifacts.sha256'" in job and "'install-linked/commit'" in job
    source = inspect.getsource(RC.Release.gate)
    # (lane w501) a column carried by its key never stands for the linked rows or the fast table: those are asked of
    # the evidence table (linked_owed, fast_owed) and run unless it holds them for this commit
    plan = inspect.getsource(RC.Release.gate_plan)
    assert 'plan["linked"] = forced or self.linked_owed(vendor)' in plan and 'forced or self.fast_owed(vendor)' in plan
    # (lane w507) the device table of this GPU is a part of the gate too: no job only when nothing of the five is owed
    assert "if not (run_cols or smoke or linked or fast or devices):" in source
    # (the job's words are gate_env's; a submitted job is read by read_gate, which writes the rows and the table)
    assert '"CAPI_FAST_CHECKS=" + str(self.checks)' in inspect.getsource(RC.Release.gate_env)
    read = inspect.getsource(RC.Release.read_gate)
    assert 'self.write_fast(vendor, st["tag"], dest)' in read and 'self.write_linked(vendor, st["tag"], dest)' in read
    assert "return self.read_gate(vendor, st, cols, inputs, logs)" in source
    assert RC.LINKED_WORD == {"nvidia": "cuda", "amd": "hip"}
    run = _linked_run(tmp_path, {"go-hip": 0})
    release = RC.Release.__new__(RC.Release)
    release.state = {"commit": "c" * 40}
    seen = []
    monkeypatch.setattr(RC.Release, "linux_artifacts", lambda self: "a" * 64)
    monkeypatch.setattr(RC, "git", lambda *a: "c" * 40)
    monkeypatch.setattr(RC.VT, "write_install", lambda root, d, job, unit: seen.append((d, job, unit)) or (0, "written"))
    monkeypatch.setattr(RC.VT, "install_gate", lambda root, sha, digest, linked, languages: [])
    (run / "artifacts.sha256").write_text("b" * 64 + "\n")
    with pytest.raises(RC.Failed, match="installed other wheels"):
        release.write_linked("amd", "tag-1", tmp_path)
    assert seen == []
    (run / "artifacts.sha256").write_text("a" * 64 + "\n")
    release.write_linked("amd", "tag-1", tmp_path)
    assert seen == [(run, "tag-1", "hip")]
    monkeypatch.setattr(RC.VT, "install_gate", lambda root, sha, digest, linked, languages: ["install go-hip: stale"])
    with pytest.raises(RC.Failed, match="go-hip: stale"):
        release.write_linked("amd", "tag-1", tmp_path)


def test_a_deliberate_mistake_check_that_writes_no_rows_fails_the_freeze_by_name(tmp_path, monkeypatch):
    r, calls = _freezing(tmp_path, monkeypatch, [0], sabotage_rows=False)
    with pytest.raises(RC.Failed, match="deliberate-mistake rows of cccccccccccc after the check .*sabotage go: no "
                                        "verdict in the forms table"):
        r.release_sabotage(COMMIT, r.dir / "logs")


@pytest.mark.parametrize("kw,named", [(dict(replay="red"), "adapter c: failed"),
                                      (dict(tl_rc=1), "native tl: failed"),
                                      (dict(commit="d" * 40), "no evidence table of cccccccccccc")])
def test_the_freeze_refuses_a_red_or_foreign_release_run_by_name(tmp_path, monkeypatch, kw, named):
    r, _ = _freezing(tmp_path, monkeypatch, [1, 1], **kw)
    with pytest.raises(RC.Owed):
        r.step_freeze_commit()
    with pytest.raises(RC.Failed, match=named):
        r.step_freeze_commit()
    assert r.commit is None


def test_the_freeze_refuses_a_red_forms_language_by_name_before_the_box_run(tmp_path, monkeypatch):
    r, calls = _freezing(tmp_path, monkeypatch, [0], forms_red="go")
    with pytest.raises(RC.Failed, match="forms tests of cccccccccccc .*forms go: rc 1"):
        r.step_freeze_commit()
    assert r.commit is None and not any("check" in c for c in calls)        # nothing submitted to the box
    assert not (RC.ROOT / "docs/tests/latest" / RC.VT.FORMS_TABLE).exists()  # nothing written


def test_the_forms_rows_run_again_when_an_adapter_file_changes(tmp_path, monkeypatch):
    r, calls = _freezing(tmp_path, monkeypatch, [0])
    r.release_forms(COMMIT)
    assert sum(c[:2] == ["bash", "tools/ops/adapter_forms.sh"] for c in calls) == 1
    r.release_forms(COMMIT)                                                  # every row of its key: nothing run
    assert sum(c[:2] == ["bash", "tools/ops/adapter_forms.sh"] for c in calls) == 1
    changed = dict(_BLOBS, **{"go/mojolearn/mojolearn.go": "4" * 40})
    monkeypatch.setattr(RC.VT, "tree_blobs", lambda repo, sha="HEAD": dict(changed))
    assert RC.VT.forms_gate(RC.ROOT, COMMIT) == ["forms go: stale (proven at cccccccccc; its inputs changed since)"]
    r.release_forms(COMMIT)
    assert sum(c[:2] == ["bash", "tools/ops/adapter_forms.sh"] for c in calls) == 2
    assert RC.VT.forms_gate(RC.ROOT, COMMIT) == []


def test_the_admitted_columns_join_the_verdict_table_and_the_publish_gate_reads_them(tmp_path, monkeypatch):
    r, _ = _freezing(tmp_path, monkeypatch, [0])
    with pytest.raises(RC.Owed):
        r.step_freeze_commit()
    r.step_freeze_commit()
    reports = {c: put(r.rel / "reports" / ("%s.json" % c), evidence(c)) for c in RC.COLUMNS}
    ok, problems = RC.VT.release_gate(RC.ROOT, COMMIT, tuple(RC.COLUMNS))
    assert not ok and sorted(p.split(":")[0] for p in problems) == ["verify cpu-arm64-macos", "verify cuda",
                                                                     "verify hip", "verify metal"]
    rc, _ = RC.VT.add_columns(RC.ROOT, reports, COMMIT)
    assert rc == 0 and RC.VT.release_gate(RC.ROOT, COMMIT, tuple(RC.COLUMNS)) == (True, [])
    assert RC.VT.release_gate(RC.ROOT, "e" * 40, ("cpu",))[1][0].startswith("the evidence table is of cccc")
    # the publish gate requires the nine forms rows: a missing one and a red one are named, a missing table too
    latest = RC.ROOT / "docs/tests/latest"
    fhead, frows = RC.VT.read_table(latest, RC.VT.FORMS_TABLE)
    frows.pop(("forms", "r"))
    frows[("forms", "lean")] = dict(frows[("forms", "lean")], verdict="failed")
    RC.VT.write_table(latest, frows, RC.VT.FORMS_TABLE, sha=COMMIT, column="forms")
    ok, problems = RC.VT.release_gate(RC.ROOT, COMMIT, tuple(RC.COLUMNS))
    assert not ok and sorted(problems) == ["forms lean: failed", "forms r: no verdict in the forms table"]
    (latest / RC.VT.FORMS_TABLE).unlink()
    ok, problems = RC.VT.release_gate(RC.ROOT, COMMIT, tuple(RC.COLUMNS))
    assert not ok and len(problems) == 1 and problems[0].startswith("forms: no forms table")


def test_a_measurement_build_runs_build_linux_only():
    assert "native-checks" not in RC.STEPS and "native_checks" not in RC.KEPT
    src = RC.source()
    assert '"", "build-linux", False' in src
    assert not (TOOLS / "release_native_checks.py").exists()
    assert RC.Candidate.measurement_build and not RC.Release.measurement_build and not RC.Candidate.uses_tree


def test_the_command_is_the_package_and_one_name_set_here_is_set_for_every_step(monkeypatch):
    """(lane w506) tools/release_capi.py holds no step: every name is the package's (tools/release_tool/), each
    method defined once, and a shared name replaced on the command's module is replaced in every module of the
    package (what every test in this file relies on when it replaces run, git or EVIDENCE)."""
    command = (TOOLS / "release_capi.py").read_text()
    assert "\n    def step_" not in command and "\nclass Release" not in command
    seen = {}
    for part in RC.PARTS:
        for line in Path(part.__file__).read_text().splitlines():
            if line.startswith("    def ") and not line.startswith("    def __init__"):
                name = line.split("(")[0].split()[-1]
                assert name not in seen, "%s is defined in %s and %s" % (name, seen[name], part.__name__)
                seen[name] = part.__name__
    for step in RC.STEPS:
        assert callable(getattr(RC.Release, "step_" + step.replace("-", "_"))), step
    marker = object()
    with monkeypatch.context() as patch:
        patch.setattr(RC, "run", marker)
        assert all(vars(part)["run"] is marker for part in RC.PARTS)
    assert all(vars(part)["run"] is vars(RC.base)["run"] and vars(part)["run"] is not marker for part in RC.PARTS)
    with pytest.raises(AttributeError):
        RC.no_such_name_in_the_release_tool


@pytest.mark.parametrize("version, tag", [("0.9.1", "go/mojolearn/v0.9.1"), ("0.9.2rc1", "go/mojolearn/v0.9.2-rc.1"),
                                          ("0.10.0rc12", "go/mojolearn/v0.10.0-rc.12")])
def test_the_go_module_tag_is_the_subdirectory_and_the_semver_of_the_release(version, tag):
    assert RC.go_module_tag(version) == tag


@pytest.mark.parametrize("version", ["2.0.0", "0.9", "0.9.1.dev3", "0.9.1+local", "0.10.0a2", "1.0.0b10"])
def test_the_go_module_tag_refuses_a_version_it_cannot_carry(version):
    with pytest.raises(RC.Failed):
        RC.go_module_tag(version)


def test_the_record_step_tags_the_go_module_on_the_frozen_commit_with_the_release_tag():
    src = RC.source()
    record = src[src.index("    def step_record(self):"):src.index("    def evidence_context(self):")]
    # (lane w506) on the records commit when the release made one, else the frozen commit (release_ref_commit)
    assert 'git("tag", t, target)' in record and 'for t in ("v" + self.version, go_tag):' in record
    assert "target = self.release_ref_commit()" in record
    assert 'git("push", "-q", "--atomic", "origin", "v" + self.version, go_tag)' in record


def _immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path)
    r = RC.Release(argparse.Namespace(version=VERSION))
    r.state["commit"] = COMMIT
    r.rel.mkdir(parents=True)
    return r


def test_draft_upload_resume_and_sealed_retry(tmp_path, monkeypatch):
    r = _immutable(tmp_path, monkeypatch)
    assets = [r.rel / "wheel.whl", r.rel / "SHA256SUMS"]
    for p in assets:
        p.write_text(p.name)
    hashes = RC.asset_hashes(assets)
    tag = r.gate_tag
    assert tag != r.candidate_tag
    draft = dict(tag_name=tag, id=55, draft=True, target_commitish=COMMIT, assets=[])
    events = []

    def api(endpoint, *args):
        if endpoint == "immutable-releases":
            return dict(enabled=True)
        if endpoint.startswith("git/matching-refs/"):
            return [] if draft["draft"] else [dict(ref="refs/tags/" + tag, object=dict(sha=COMMIT))]
        if endpoint.startswith("releases?"):
            return [[draft]] if events else [[]]
        if endpoint == "releases":
            assert "draft=true" in args and "target_commitish=" + COMMIT in args
            events.append("created")
        else:
            assert endpoint == "releases/55"
            if "PATCH" in args:
                assert "draft=false" in args and "prerelease=true" in args
                assert len(draft["assets"]) == 2
                draft.update(draft=False, immutable=True)
                events.append("published")
        return draft

    # (lane w506) THE UPLOAD IS ONE FILE A COMMAND, smallest first, each tried again when the network cuts it: the
    # half-made asset of a cut try is deleted from the draft (read back from GitHub) and the file is sent again, in the
    # same call. Here the first try of the wheel is cut.
    cut = {"wheel.whl": 1}
    ids = iter(range(100, 200))

    def upload(cmd, log, check=True, **_kw):
        cmd = [str(c) for c in cmd]
        if cmd[:4] == ["gh", "api", "-X", "DELETE"]:
            gone = int(cmd[4].rsplit("/", 1)[1])
            assert [a for a in draft["assets"] if a["id"] == gone and a["state"] != "uploaded"]
            draft["assets"][:] = [a for a in draft["assets"] if a["id"] != gone]
            events.append("leftover deleted")
            return 0
        assert cmd[:4] == ["gh", "release", "upload", tag] and "--clobber" not in cmd and draft["draft"]
        assert len(cmd) == 7 and check is False
        p = Path(cmd[6])
        if cut.get(p.name):
            cut[p.name] -= 1
            draft["assets"].append(dict(id=next(ids), name=p.name, state="starter", digest=None))
            return 1
        draft["assets"].append(dict(id=next(ids), name=p.name, state="uploaded", digest="sha256:" + hashes[p]))
        events.append(p.name)
        return 0

    monkeypatch.setattr(RC, "run", upload)
    monkeypatch.setattr(RC.time, "sleep", lambda seconds: None)
    r.github = api
    r.seal_release(tag, assets, hashes, "test")
    assert "upload" not in r.state                                 # the progress record is gone when it is done
    r.seal_release(tag, assets, hashes, "test")                    # sealed: read again, nothing sent
    r.seal_release(tag, assets, hashes, "test")
    assert events == ["created", "leftover deleted", "wheel.whl", "SHA256SUMS", "published"]
    draft["assets"][0]["digest"] = "sha256:" + "0" * 64
    with pytest.raises(RC.Failed, match="changed asset"):
        r.seal_release(tag, assets, hashes, "test")


def test_off_switch_and_wrong_commit_block_upload(tmp_path, monkeypatch):
    r = _immutable(tmp_path, monkeypatch)
    r.github = lambda *args: dict(enabled=False)
    with pytest.raises(RC.Failed, match="enable immutable"):
        r.seal_release(r.gate_tag, [], {}, "test")
    r.github = lambda *args: [dict(ref="refs/tags/" + r.gate_tag, object=dict(sha="wrong"))]
    with pytest.raises(RC.Failed, match="frozen commit"):
        r.check_tag(r.gate_tag, required=False)


def test_candidate_rejects_changed_gate_input_and_wrong_matlab_run(tmp_path, monkeypatch):
    r = _immutable(tmp_path, monkeypatch)
    r.state["gate_assets"] = {"wheel.whl": "0" * 64}
    (r.rel / "wheel.whl").write_text("changed")
    monkeypatch.setattr(RC.VT, "read_table", lambda *a: ({}, {("install", RC.VT.MLTBX): {"job": "gh-12"}}))
    info = dict(head_sha=COMMIT, head_branch="other-tag", path=".github/workflows/matlab-toolbox.yml",
                conclusion="success")
    r.github = lambda endpoint: info
    with pytest.raises(RC.Failed, match="wrong MATLAB"):
        r.toolbox_assets()
    info["head_branch"] = r.gate_tag

    def download(cmd, log):
        assert cmd[:4] == ["gh", "run", "download", "12"]
        folder = Path(cmd[-1])
        p = folder / ("mojolearn-%s.mltbx" % VERSION)
        p.write_text("toolbox")
        (folder / "MLTBX-SHA256SUMS").write_text(RC.sha256(p) + "  " + p.name + "\n")

    monkeypatch.setattr(RC, "run", download)
    with pytest.raises(RC.Failed, match="changed after"):
        r.seal_candidate([])
    package, _ = r.toolbox_assets()
    package.write_text("changed")
    with pytest.raises(RC.Failed, match="checksum mismatch"):
        r.toolbox_assets()


def test_inbox_refresh_only_for_local_freeze_and_publication(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path)
    monkeypatch.setattr(RC, "REPO", RC.security_inbox.REPO)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(RC.security_inbox, "release_notice", lambda: calls.append("refresh"))
    monkeypatch.setattr(RC.Release, "go", lambda self: 0)
    monkeypatch.setattr(RC, "git", lambda *a: COMMIT)
    monkeypatch.setattr(RC, "read_versions", lambda: {"adapter": VERSION})
    RC.main([VERSION, "--plan"])
    RC.main([VERSION, "--only", "build-linux"])
    RC.main(["candidate", "--commit", COMMIT])
    assert calls == []
    RC.main([VERSION])
    RC.main([VERSION, "--only", "publish", "--publish", "pypi"])
    assert calls == ["refresh", "refresh"]
    monkeypatch.setenv("CI", "true")
    RC.main([VERSION])
    assert calls == ["refresh", "refresh"]


def test_owed_publication_does_not_fall_through_to_version_tags(tmp_path, monkeypatch):
    r = _publish_ready(tmp_path, monkeypatch, "pypi")
    del r.state["steps"]["admit"]
    r.args.only = "publish,published,record"
    r.step_record = lambda: pytest.fail("must not tag")
    r.step_published = lambda: pytest.fail("must not test a missing package")
    assert r.go() == 1
    assert r.state["steps"]["publish"]["status"] == "owed"


def test_publish_workflow_requires_the_dispatched_immutable_tag_before_downloading():
    import yaml
    directory = TOOLS.parent / ".github" / "workflows"
    wf = yaml.safe_load((directory / "release-provenance.yml").read_text())
    download = wf["jobs"]["candidate"]["steps"][1]["run"]
    # (lane w506: sealed artifacts, then channels) the workflow runs from the channel ref with the current tooling, so
    # it no longer asks to be running ON the tag: what it may publish is proven by the seal, hashed right after the
    # download of the immutable release's files
    assert 'test "$GITHUB_REF"' not in download
    assert download.index("--jq .immutable)") < download.index("gh release download")
    steps = [s.get("run", "") for s in wf["jobs"]["candidate"]["steps"]]
    assert any("release_seal.py check --dir dist --seal-sha256" in s for s in steps[2:])
    matlab = yaml.safe_load((directory / "matlab-toolbox.yml").read_text())
    assert "gate-inputs-" in matlab[True]["workflow_dispatch"]["inputs"]["tag"]["description"]


def test_promotion_retry_does_not_repeat_evidence_or_tags(tmp_path, monkeypatch):
    r = _immutable(tmp_path, monkeypatch)
    r.args.publish = "pypi"
    r.state["steps"]["published"] = dict(status="done", publish="pypi")
    calls = []
    r.record_and_tag = lambda: calls.append("tags") or "recorded"
    results = iter([1, 0])

    # (lane w506, 2026-12-19) THE RELEASE ON THE VERSION TAG: MATLAB's File Exchange lists only GitHub releases whose
    # tag is a version, so the record step makes the release v<version>, the latest, with the candidate's toolbox
    # attached (version_release); the sealed candidate release is left as it is
    # (2026-12-19) and with the release's manifest (NATIVE-ARCHIVES.txt: what the R package's install_mojolearn()
    # reads), written from the sealed candidate's sums and checked against the published files once it is up
    def gh(cmd, *args, **kwargs):
        cmd = [str(c) for c in cmd]
        if cmd[:3] == ["gh", "release", "download"]:
            assert cmd[3] == r.candidate_tag and "*.mltbx" in cmd
            folder = Path(cmd[cmd.index("--dir") + 1])
            (folder / ("mojolearn-%s.mltbx" % r.version)).write_bytes(b"toolbox")
            return 0
        assert cmd[:4] == ["gh", "release", "create", "v" + r.version] and "--latest" in cmd and "--verify-tag" in cmd
        assert cmd[-2].endswith("mojolearn-%s.mltbx" % r.version) and cmd[-1].endswith("NATIVE-ARCHIVES.txt")
        calls.append("promotion")
        return next(results)

    def manifest(self, folder):
        (Path(folder) / "NATIVE-ARCHIVES.txt").write_text("# release %s c_api 1 schema 1\n" % self.version)
        return Path(folder) / "NATIVE-ARCHIVES.txt"

    monkeypatch.setattr(RC, "run", gh)
    monkeypatch.setattr(RC.Release, "release_assets", lambda self, tag: None)          # not there yet
    monkeypatch.setattr(RC.Release, "release_manifest", manifest)
    monkeypatch.setattr(RC.Release, "manifest_published", lambda self, folder: "its manifest matches the files")
    with pytest.raises(RC.Failed, match="retry the record step"):
        r.step_record()
    resumed = RC.Release(r.args)
    resumed.record_and_tag = lambda: pytest.fail("already tagged")
    # (lane w505) main is moved last, by its own method (its own test below): never a real push from a test
    resumed.move_main = lambda: calls.append("main") or "main moved"
    line = resumed.step_record()
    assert line == ("recorded; the release v%s is on GitHub with mojolearn-%s.mltbx, NATIVE-ARCHIVES.txt, the latest; "
                    "its manifest matches the files; main moved" % (r.version, r.version))
    assert calls == ["tags", "promotion", "promotion", "main"]


def test_release_sbom_is_stable_and_sealed_with_the_gated_assets(tmp_path, monkeypatch):
    r = _immutable(tmp_path, monkeypatch)
    name = "libtest.so"
    packed = b"compressed"
    row = {"sha256": capi_wheel.sha256_bytes(packed),
           "members": [{"file": name, "sha256": "f" * 64}]}
    files = {"mojolearn/lib/columns.json": json.dumps({"packs": [row]}).encode(),
             "mojolearn/lib/test.pack": packed}
    wheel = capi_wheel.write_wheel(r.rel, "mojolearn-core", VERSION, "test", files,
                                   f"Name: mojolearn-core\nVersion: {VERSION}\nRequires-Dist: numpy>=1\n".encode(), "")
    native = r.rel / "mojolearn-test.tar.gz"
    native.write_bytes(b"native")
    toolbox = r.rel / "mojolearn-test.mltbx"
    toolbox.write_bytes(b"toolbox")
    r.toolbox_assets = lambda: [toolbox]
    r.state["gate_assets"] = {p.name: RC.sha256(p) for p in [wheel, native]}
    sealed = []
    r.seal_release = lambda tag, paths, hashes, title: sealed.append((tag, paths, hashes))
    r.seal_candidate([])
    tag, paths, hashes = sealed[0]
    # (lane w506) the seal is the last file: it names every other one, the SBOM included
    seal, sbom = paths[-1], paths[-2]
    assert seal.name == "release-seal.json" and hashes[seal] == RC.sha256(seal)
    assert tag == r.candidate_tag and sbom.name == f"mojolearn-{VERSION}.cdx.json"
    assert hashes[sbom] == RC.sha256(sbom)
    doc = json.loads(sbom.read_text())
    assert COMMIT in doc["metadata"]["component"]["externalReferences"][0]["url"]
    entries = {c["bom-ref"]: c for c in doc["components"]}
    assert set(entries) == {wheel.name, native.name, toolbox.name}
    assert entries[wheel.name]["properties"][0]["value"] == "numpy>=1"
    assert any(c.get("components", [{}])[0].get("name") == name for c in entries[wheel.name]["components"])
    r.state["gate_assets"] = dict(reversed(list(r.state["gate_assets"].items())))
    r.seal_candidate([])
    assert sealed[1][2][sbom] == hashes[sbom]
    with pytest.raises(ValueError, match="version"):
        RC.release_sbom.inventory("9.9.9", COMMIT, {wheel: hashes[wheel]})


# ---------------------------------------------------------------- the GPU gate's verdict names the red part (w496)
GATE_FAST_RED = ("result: red: the fast checks on this GPU: 8 of 31 failed ## mcrisk_copula ## hdbscan_native "
                 "(rc 1; fast-checks.log)")


@pytest.mark.parametrize("line, words", [
    (GATE_FAST_RED, "red (rc 1): the fast checks on this GPU: 8 of 31 failed"),
    ("result: red: the linked languages on this GPU: go-cuda: red: x", "red (rc 1): the linked languages on this GPU"),
    ("result: red: the installed smoke: verify failed (smoke.log)", "red (rc 1): the installed smoke: verify failed"),
    ("result: red: the downloads: FAILED a.whl (downloads.txt)", "red (rc 1): the downloads: FAILED a.whl"),
])
def test_a_red_gate_is_reported_by_the_part_the_gate_names(tmp_path, line, words):
    """tools/release_core_columns.py gate_result: the 0.9.1 gates' smoke passed and the fast checks were red, yet the
    job's SUMMARY.md (and tools/release_capi.py after it) said "installed smoke red". The gate's own result line is
    the verdict; the smoke is named only when the gate names it."""
    summary = put(tmp_path / "SUMMARY.md", "# CPU box checks t suite capi-gpu-gate\n\ncolumns: c verify: quick\n%s\n\n"
                  "linked languages: green\nfast checks: red\n" % line)
    said = CC.gate_result(1, summary)
    assert said.startswith(words)
    if "installed smoke" not in line:
        assert "smoke" not in said


def test_a_gate_with_no_result_line_or_a_green_one_is_red_by_its_rc_and_never_a_smoke(tmp_path):
    assert CC.gate_result(0, tmp_path / "missing.md") == "green"
    for summary in (tmp_path / "missing.md", put(tmp_path / "empty.md", "# no result here\n")):
        said = CC.gate_result(2, summary)
        assert said.startswith("red (rc 2): the GPU gate job wrote no result line") and "smoke" not in said
    said = CC.gate_result(3, put(tmp_path / "green.md", "result: green\n"))
    assert said.startswith("red (rc 3)") and "smoke" not in said


def test_the_columns_job_and_the_gate_job_name_the_red_part():
    import inspect
    source = inspect.getsource(CC.job)
    assert 'gate_result(g.returncode, res / "SUMMARY.md")' in source and '["GPU gate " + gate]' in source
    assert "installed smoke " not in source and "smoke.log" not in source
    assert source.index("gate_result(g.returncode") < source.index('.replace(res / "gate-SUMMARY.md")')
    gate = (RC.ROOT / "tools" / "ops" / "capi_gpu_gate_job.sh").read_text()
    assert 'echo "result: red: the downloads: ' in gate and 'echo "result: red: the installed smoke: ' in gate
    assert 'echo "result: red: the fast checks on this GPU: ' in gate
    assert 'echo "result: red: the linked languages on this GPU: ' in gate


@pytest.mark.parametrize("how", ["keychain", "credentials-file", "provider-env"])
def test_the_crates_take_a_credential_cargo_holds_itself_with_no_token_in_the_environment(tmp_path, monkeypatch, how):
    """Cargo's own credential providers (the macOS Keychain, `cargo login`'s file) are enough: the tool asks only
    whether cargo has a place to look, never for the token, and hands the publish to cargo."""
    keychain = '[registry]\nglobal-credential-providers = ["cargo:token", "cargo:macos-keychain"]\n'
    r = _crates_ready(tmp_path, monkeypatch, token="", cargo_config=keychain if how == "keychain" else None)
    home = tmp_path / "cargo-home"
    if how == "credentials-file":
        (home / "credentials.toml").write_text("")
    if how == "provider-env":
        monkeypatch.setenv("CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS", "cargo:token cargo:macos-keychain")
    source = RC.cargo_credential_source()
    assert source and "token-value" not in source
    assert ("macos-keychain" in source) == (how != "credentials-file")
    assert "crates.io: " in r.step_crates()
    assert [c[:4] for c in r.calls if c[0] == "cargo"] == [("cargo", "publish", "-p", c, ) for c in RC.CRATES]


# ---------------------------------------------------------------- lane w501 (2026-12-18): the release after 0.9.1
# THE GATES' OWN INPUTS (stage-linux), THE CARRY (each step keyed on what it consumes), THE FROZEN TREE AND BRANCH,
# the gate's part verdicts. Fixtures: real wheels (fixed zip times, so the same files give the same bytes) whose
# mojolearn/lib/ holds a CPU front, two NVIDIA identical fronts with a unit each, the AMD front, the fast fronts and
# a shared library; a fake box that records what each submit asked and answers green.
CORE_W = "mojolearn_core-%s-py3-none-manylinux_2_28_x86_64.whl" % VERSION
NV_W = "mojolearn_nvidia-%s-py3-none-manylinux_2_28_x86_64.whl" % VERSION
AMD_W = "mojolearn_amd-%s-py3-none-manylinux_2_28_x86_64.whl" % VERSION


def _zput(z, name, data):
    z.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), data)


def _linux_dist(r, unit89=b"unit-89", shared=b"math", fast80=b"fast-80", nv_runtime=None, row89=None, units=None,
                unit80=b"unit-80", row80=None):
    """The Linux wheels of R's freeze in dist/linux/ with their SHA256SUMS; columns.json (in the core wheel, as a
    release ships it) names every front with its sha256. (audit w501a) NV_RUNTIME: a runtime library of the core
    wheel's name shipped by the NVIDIA wheel too; ROW89 / ROW80: more fields of the sm_89 / sm_80 identical front's
    columns.json row; UNITS: units.json's rows in the core wheel. NVIDIA's ONE verified library (the column `cuda`) is
    sm_80's (tools/ops/release_targets.py VERIFY): UNIT80 is a unit of it, UNIT89 a unit of a library no column
    verifies (the gate machine's own GPU's)."""
    import hashlib
    import shutil
    libs = {CORE_W: {"libmojolearn_core.so": b"cpu", "libmojolearn_unit_trees.so": b"unit-cpu",
                     "libMojolearnMath.so": shared},
            NV_W: {"libmojolearn_core_sm_89_identical.so": b"front-89",
                   "libmojolearn_unit_trees_sm_89_identical.so": unit89,
                   "libmojolearn_core_sm_80_identical.so": b"front-80",
                   "libmojolearn_unit_trees_sm_80_identical.so": unit80,
                   "libmojolearn_core_sm_80_fast.so": fast80},
            AMD_W: {"libmojolearn_core_gfx942_identical.so": b"front-942",
                    "libmojolearn_core_gfx942_fast.so": b"fast-942"}}
    if nv_runtime is not None:
        libs[NV_W]["libMojolearnMath.so"] = nv_runtime
    columns = [dict({"library": f[3:].rsplit(".", 1)[0], "file": f, "sha256": hashlib.sha256(d).hexdigest()},
                    **((row89 or {}) if "sm_89" in f else (row80 or {}) if "sm_80_identical" in f else {}))
               for files in libs.values() for f, d in sorted(files.items()) if capi_wheel.LIB_RE.match(f)]
    out = r.dist("linux")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name, files in libs.items():
        with zipfile.ZipFile(out / name, "w") as z:
            _zput(z, "mojolearn/__init__.py", b"")
            for f, d in sorted(files.items()):
                _zput(z, "mojolearn/lib/" + f, d)
            if name == CORE_W:
                _zput(z, "mojolearn/lib/columns.json", json.dumps({"columns": columns}).encode())
                if units is not None:
                    _zput(z, "mojolearn/lib/units.json", json.dumps({"units": units}).encode())
    (out / "SHA256SUMS").write_text("".join("%s  %s\n" % (RC.sha256(out / n), n) for n in sorted(libs)))
    return out


def _gate_release(tmp_path, monkeypatch, commit=COMMIT, **dist):
    """A Release of VERSION frozen at COMMIT whose Linux wheels are built and staged (stage-linux done), whose evidence
    table holds the linked rows, the fast table and (lane w507) the device table of the commit (linked_owed,
    fast_owed, devices_owed: []). The device part of a gate has its own tests
    (tools/tests/test_release_device_tables.py)."""
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                      plan=False, refreeze=False))
    r.state["commit"] = commit
    _freeze_files(r, **dist)
    monkeypatch.setattr(RC.Release, "linked_owed", lambda self, vendor: [])
    monkeypatch.setattr(RC.Release, "linked_carry", lambda self, vendor: [])
    monkeypatch.setattr(RC.Release, "fast_owed", lambda self, vendor: [])
    monkeypatch.setattr(RC.Release, "devices_owed", lambda self, vendor: [])
    return r


def _freeze_files(r, **dist):
    _linux_dist(r, **dist)
    r.state["linux_sums_sha256"] = RC.sha256(r.dist("linux") / "SHA256SUMS")
    # (audit w501a: a gate checks the Linux files on disk are still the staged ones)
    r.state["linux_assets"] = {str(p.relative_to(r.rel)): RC.sha256(p) for p in sorted(r.dist("linux").iterdir())}
    r.state["steps"]["stage-linux"] = dict(status="done", line="fixture")
    r.save()


def _fake_box(r, monkeypatch, red=()):
    """The boxes and git of R's gates: a submit (NVIDIA `submit --env ...`, AMD `do_amd_steward.sh run`) is recorded as
    (its env, its script); a fetch answers the last submit as the job would: each asked column's evidence and
    core-verify/columns.json (rc 1 for a column in RED), the gate's summary with its part verdicts."""
    box = {"submitted": []}

    def fake_git(*a, check=True):
        a = a[2:] if a[:1] == ("-C",) else a
        return r.commit if a[0] == "rev-parse" else ""
    monkeypatch.setattr(RC, "git", fake_git)
    monkeypatch.setattr(RC, "tag_of_job", lambda job, lane: "tag-" + job)
    monkeypatch.setattr(RC, "newest_tag", lambda prefix: "tag-amd-%d" % len(box["submitted"]))

    def run(cmd, log, env=None, check=True, cwd=None):
        cmd = [str(c) for c in cmd]
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("")
        if "submit" in cmd:
            envs = dict(cmd[i + 1].split("=", 1) for i, c in enumerate(cmd) if c == "--env")
            box["submitted"].append((envs, cmd[-1]))
            log.write_text("queued nvc1-%d\n" % len(box["submitted"]))
        elif cmd[:3] == ["bash", "tools/do_amd_steward.sh", "run"]:
            words = cmd[-1].split(" bash ")
            box["submitted"].append((dict(w.split("=", 1) for w in words[0].split()), words[1]))
        elif "fetch" in cmd:
            envs, _script = box["submitted"][-1]
            dest = Path(cmd[cmd.index("--dest") + 1]) / "box-out"
            cols = [c for c in envs.get("CORE_COLUMNS", "").split(",") if c]
            record = {}
            for c in cols:
                put(dest / "core-verify" / c / "core-verify.json", evidence(c))
                record[c] = dict(library=RC.COLUMNS[c][1], library_sha256=r.library_sha(RC.COLUMNS[c][1]),
                                 rc=1 if c in red else 0)
            smoke = "carried: earlier" if envs.get("CAPI_SMOKE") == "carried" else "green"
            # (audit w501a) the job names the SHA256SUMS it ran (CAPI_SUMS_SHA256 pinned it) and its GPU (box.txt)
            gate = ("# CPU box checks t suite capi-gpu-gate\n\ncolumns: x verify: quick\nresult: green\n\n"
                    "verdict downloads: green\nverdict smoke: %s\nverdict linked: not run: x\nverdict fast: not run: x\n"
                    "inputs: %s\n" % (smoke, box.get("inputs", envs.get("CAPI_SUMS_SHA256", ""))))
            put(dest / "box.txt", box.get("gpu") or ("NVIDIA L40S, 550.54\nhost pod-1\n" if "sm_89" in
                                                     envs.get("CAPI_EXPECT_AUTO", "") else
                                                     "GPU[0] : Card series: AMD Instinct MI300X OAM\nhost droplet\n"))
            if cols:
                put(dest / "core-verify" / "columns.json", dict(columns=record))
                put(dest / "gate-SUMMARY.md", gate)
                put(dest / "SUMMARY.md", "# core verify columns\n\nresult: %s\n" % (
                    "red: %s rc 1" % ",".join(red) if red else "green"))
            else:
                put(dest / "SUMMARY.md", gate)
        return 0
    monkeypatch.setattr(RC, "run", run)
    return box


def test_stage_linux_stages_the_linux_files_alone_and_the_gates_need_only_it(tmp_path, monkeypatch):
    """1. GATES IN PARALLEL WITH THE MAC BUILD: stage-linux puts exactly what a GPU gate downloads (the Linux wheels and
    SHA256SUMS, the keys bundle, the Linux native archives and NATIVE-SHA256SUMS, the fast checks' programs) on its
    own immutable gate-linux tag, owed before build-linux; the gates wait for it alone and download from that tag."""
    r = _gate_release(tmp_path, monkeypatch)
    r.state["steps"].pop("stage-linux")
    with pytest.raises(RC.Owed, match=r"not staged yet \(stage-linux\)"):
        r.gate("amd")
    with pytest.raises(RC.Owed, match="build-linux has not passed"):
        r.step_stage_linux()
    r.state["steps"]["build-linux"] = dict(status="done", line="fixture")
    archive = put(r.native("linux") / ("mojolearn-%s-manylinux_2_35_x86_64.tar.gz" % VERSION), "core")
    put(r.native("linux") / "NATIVE-SHA256SUMS", "%s  %s\n" % (RC.sha256(archive), archive.name))
    fast = r.rel / RC.FAST_DIR
    programs = ["fast-checks-%s.tar.gz" % t for t in RC.VT.CT.FAST_TARGETS]
    for n in programs:
        put(fast / n, n)
    put(fast / RC.FAST_SUMS, "".join("%s  %s\n" % (RC.sha256(fast / n), n) for n in programs))
    sealed = []
    r.seal_release = lambda tag, assets, hashes, title: sealed.append((tag, [p.name for p in assets]))
    assert "gate-linux-" in r.step_stage_linux()
    tag, names = sealed[0]
    assert tag == "gate-linux-%s-%s" % (VERSION, COMMIT[:12]) == r.linux_tag and tag != r.gate_tag
    assert sorted(names) == sorted([CORE_W, NV_W, AMD_W, "SHA256SUMS", RC.CC.KEYS_BUNDLE, archive.name,
                                    "NATIVE-SHA256SUMS", *programs, RC.FAST_SUMS])
    assert r.state["linux_sums_sha256"] == RC.sha256(r.dist("linux") / "SHA256SUMS")
    assert set(r.state["linux_assets"]) >= {"dist/linux/" + CORE_W, "dist/linux/" + NV_W, "dist/linux/" + AMD_W}
    # the gate is submitted from the staged tag, while no macOS wheel exists
    r.state["steps"]["stage-linux"] = dict(status="done", line="fixture")
    box = _fake_box(r, monkeypatch)
    monkeypatch.setattr(RC.Release, "linked_owed", lambda self, vendor: ["install go-hip: no verdict"])
    with pytest.raises(RC.Owed, match="submitted"):
        r.gate("amd")
    envs, script = box["submitted"][0]
    assert envs["CAPI_CANDIDATE_TAG"] == r.linux_tag and not r.dist("macos").exists()
    assert envs["CORE_COLUMNS"] == "hip" and script == RC.COLUMN_JOB
    assert r.state["steps"]["gate-amd"]["inputs"] == r.state["linux_sums_sha256"]


def test_a_refreeze_with_equal_library_shas_carries_the_columns_and_submits_no_gate(tmp_path, monkeypatch):
    """2. EACH STEP KEYED ON WHAT IT CONSUMES: a gate that ran green at one freeze keeps each column (and the smoke)
    under its key; a --refreeze at a commit whose libraries and wheels are byte-equal (a check program, tooling or a
    description changed) carries every part: no box job, the columns' evidence documents are the earlier ones."""
    r = _gate_release(tmp_path, monkeypatch)
    box = _fake_box(r, monkeypatch)
    with pytest.raises(RC.Owed, match="runs: cuda, smoke"):
        r.gate("nvidia")
    # ONE VERIFICATION PER VENDOR: NVIDIA's gate verifies one column, whatever number of NVIDIA libraries ships
    assert box["submitted"][0][0]["CORE_COLUMNS"] == "cuda" and "CAPI_SMOKE" not in box["submitted"][0][0]
    assert r.gate("nvidia").startswith("green (tag-nvc1-1)")
    carry = r.state["carry"]
    assert set(carry) == {"column:cuda", "smoke:nvidia"}
    assert all(e["version"] == VERSION and e["commit"] == COMMIT for e in carry.values())
    # --refreeze at another commit, same bytes
    r.refreeze()
    assert r.state["steps"] == {} and "commit" not in r.state and r.state["freezes"][-1]["commit"] == COMMIT
    assert "carry" in r.state and "linux_sums_sha256" not in r.state
    r.state["commit"] = "d" * 40
    _freeze_files(r)
    line = r.gate("nvidia")
    assert line.startswith("carried, no box job") and "from the freeze at %s" % COMMIT[:12] in line
    assert len(box["submitted"]) == 1                                        # no gate submitted
    assert json.loads((r.rel / "reports" / "cuda.json").read_text()) == evidence("cuda")
    assert r.state["steps"]["gate-nvidia"]["inputs"] == r.state["linux_sums_sha256"]
    # --plan says so, and runs nothing
    plan = "\n".join(r.carry_plan())
    assert "cuda column" in plan and "NO box job: every part carried" in plan and len(box["submitted"]) == 1
    # --redo forces the step: every part runs
    r.args.redo = "gate-nvidia"
    with pytest.raises(RC.Owed, match="submitted"):
        r.gate("nvidia")
    assert box["submitted"][1][0]["CORE_COLUMNS"] == "cuda" and "CAPI_INSTALL_LINKED" in box["submitted"][1][0]


def test_a_refreeze_with_other_library_shas_runs_only_what_changed(tmp_path, monkeypatch):
    """Unequal keys run. A unit of ANOTHER NVIDIA library than the verified one changed (sm_89's: no column verifies
    it) -> NVIDIA's column is carried and only the smoke runs (the wheels changed): a library added or changed for
    another architecture re-verifies nothing. A unit of the verified library (sm_80's) changed -> cuda runs. A shared
    library changed -> the column runs. The linked rows run whenever the evidence table lacks them for the commit, as
    the gate job alone when the column is carried (CAPI_SMOKE=carried)."""
    r = _gate_release(tmp_path, monkeypatch)
    box = _fake_box(r, monkeypatch)
    with pytest.raises(RC.Owed):
        r.gate("nvidia")
    r.gate("nvidia")
    r.refreeze()
    r.state["commit"] = "d" * 40
    _freeze_files(r, unit89=b"unit-89 changed")
    with pytest.raises(RC.Owed, match="runs: smoke; carried: cuda carried from the freeze at cccccccccccc"):
        r.gate("nvidia")
    envs, script = box["submitted"][-1]
    assert "CORE_COLUMNS" not in envs and "CAPI_SMOKE" not in envs and script == RC.GATE_JOB
    assert "; carried: cuda carried from the freeze at cccccccccccc" in r.gate("nvidia")
    assert (r.rel / "reports" / "cuda.json").is_file()
    r.refreeze()
    r.state["commit"] = "e" * 40
    _freeze_files(r, unit89=b"unit-89 changed", unit80=b"unit-80 changed")
    with pytest.raises(RC.Owed, match="runs: cuda, smoke"):
        r.gate("nvidia")
    envs, script = box["submitted"][-1]
    assert envs["CORE_COLUMNS"] == "cuda" and "CAPI_SMOKE" not in envs and script == RC.COLUMN_JOB
    r.gate("nvidia")
    assert r.state["carry"]["column:cuda"]["commit"] == "e" * 40
    r.refreeze()
    r.state["commit"] = "1" * 40
    _freeze_files(r, unit89=b"unit-89 changed", unit80=b"unit-80 changed", shared=b"math changed")
    with pytest.raises(RC.Owed, match="runs: cuda, smoke"):
        r.gate("nvidia")
    r.gate("nvidia")
    # the same bytes again, the linked rows owed for the new commit: the gate job alone, its smoke carried
    r.refreeze()
    r.state["commit"] = "f" * 40
    _freeze_files(r, unit89=b"unit-89 changed", unit80=b"unit-80 changed", shared=b"math changed")
    monkeypatch.setattr(RC.Release, "linked_owed", lambda self, vendor: ["install go-cuda: executed at e, not f"])
    with pytest.raises(RC.Owed, match="runs: linked; carried: cuda .*; the installed smoke carried"):
        r.gate("nvidia")
    envs, script = box["submitted"][-1]
    assert script == RC.GATE_JOB and "CORE_COLUMNS" not in envs and envs["CAPI_SMOKE"] == "carried"
    assert envs["CAPI_INSTALL_LINKED"] == "1" and "CAPI_FAST_CHECKS" not in envs and envs["CAPI_VERIFY"] == "quick"


def test_a_red_part_is_never_carried_and_a_green_part_of_a_red_job_is(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    _fake_box(r, monkeypatch, red=("cuda",))
    with pytest.raises(RC.Owed):
        r.gate("nvidia")
    with pytest.raises(RC.Failed, match="gate-nvidia: red: cuda rc 1"):
        r.gate("nvidia")
    assert "column:cuda" not in r.state["carry"]
    assert "smoke:nvidia" in r.state["carry"]


def test_the_carry_is_never_across_versions_and_names_why_a_part_runs(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    key = r.column_key("cuda")
    assert key and key != r.column_key("hip") and r.column_key("metal") == ""
    assert r.carried("column:cuda", key, "gate-nvidia") == (None, "no green column:cuda in a freeze of %s yet" % VERSION)
    kept = put(tmp_path / "kept-cuda.json", evidence("cuda"))
    r.state["carry"] = {"column:cuda": dict(key=key, version="0.9.1", commit=COMMIT, report=str(kept),
                                            report_sha256=RC.sha256(kept), gpu="NVIDIA L40S, 550.54")}
    assert r.carried("column:cuda", key, "gate-nvidia")[1] == "the green column:cuda is of 0.9.1, not %s" % VERSION
    r.state["carry"]["column:cuda"]["version"] = VERSION
    assert r.carried("column:cuda", "0" * 64, "gate-nvidia")[1].startswith("its inputs changed")
    assert r.carried("column:cuda", key, "gate-nvidia")[0] is not None
    r.args.record_all = True
    assert r.carried("column:cuda", key, "gate-nvidia") == (None, "--record-all")
    # the key covers the column's own units and the shared libraries, not another library's (sm_89's units are of a
    # library no column verifies: one verification per vendor)
    r.args.record_all = False
    hip = r.column_key("hip")
    _linux_dist(r, unit89=b"other")
    assert r.column_key("cuda") == key and r.column_key("hip") == hip
    _linux_dist(r, unit80=b"other")
    assert r.column_key("cuda") != key and r.column_key("hip") == hip


def test_admit_refuses_a_gated_wheel_whose_sha_differs_from_the_candidates(tmp_path, monkeypatch):
    """1. The candidate is sealed with the SAME Linux bytes the gates ran, by sha256: admit refuses a gated wheel that
    is not the candidate's, a gate that ran other staged inputs, and the candidate step refuses a staged file that
    changed (before anything is uploaded)."""
    import re
    r = _gate_release(tmp_path, monkeypatch)
    wheels = {str(p.relative_to(r.rel)): RC.sha256(p) for p in r.dist("linux").glob("*.whl")}
    r.state["linux_assets"] = dict(wheels)
    r.state["gate_assets"] = dict(wheels)
    for vendor in ("nvidia", "amd"):
        r.state["steps"]["gate-" + vendor] = dict(status="done", line="fixture", inputs=r.state["linux_sums_sha256"])
    r.state["steps"]["candidate"] = dict(status="done", line="fixture")
    for c in RC.COLUMNS:
        put(r.rel / "reports" / ("%s.json" % c), evidence(c))
    assert r.gated_problems() == [] and r.staged_changes(r.state["gate_assets"]) == []
    name = sorted(wheels)[0]
    r.state["gate_assets"][name] = "f" * 64
    ran = []
    monkeypatch.setattr(RC, "run", lambda *a, **k: ran.append(a) or 0)
    with pytest.raises(RC.Failed, match=r"admit refuses: .*the gated wheel %s is %s, the candidate's is ffffffffffff" % (
            re.escape(Path(name).name), wheels[name][:12])):
        r.step_admit()
    assert ran == []                                                         # the admission never ran
    assert r.staged_changes(r.state["gate_assets"]) == ["%s: staged %s, now ffffffffffff" % (name, wheels[name][:12])]
    r.state["gate_assets"][name] = wheels[name]
    r.state["steps"]["gate-amd"]["inputs"] = "0" * 64
    assert r.gated_problems() == ["gate-amd ran the Linux inputs 000000000000, not the staged %s"
                                  % r.state["linux_sums_sha256"][:12]]
    # the candidate step checks the staged files before the seal
    import inspect
    source = inspect.getsource(RC.Release.step_candidate)
    assert source.index("self.staged_changes(") < source.index("self.seal_release(")


def test_the_gate_job_writes_a_verdict_line_per_part_and_can_carry_its_smoke(tmp_path):
    """4. The gate summary's parts each carry their own verdict line; tools/release_capi.py reads them by part."""
    job = (RC.ROOT / "tools" / "ops" / "capi_gpu_gate_job.sh").read_text()
    for part in RC.GATE_PARTS:
        assert 'echo "verdict %s: ' % part in job, part
    assert 'SMOKE=${CAPI_SMOKE:-run}' in job and 'if [ "$fail" = 0 ] && [ "$SMOKE" = carried ]; then' in job
    put(tmp_path / "box-out" / "gate-SUMMARY.md", "result: red: the fast checks on this GPU: x\n\nverdict downloads: "
        "green\nverdict smoke: green\nverdict linked: green\nverdict fast: red: 2 of 9 failed\n")
    put(tmp_path / "box-out" / "SUMMARY.md", "# core verify columns\n\nresult: red: GPU gate red\n")
    put(tmp_path / "box-out" / RC.LINKED_DIR / "SUMMARY.md", "verdict smoke: red: not the gate's\n")
    assert RC.Release.gate_parts(tmp_path) == {"downloads": "green", "smoke": "green", "linked": "green",
                                               "fast": "red: 2 of 9 failed"}


def test_the_freeze_pushes_its_branch_and_the_workflows_take_it(tmp_path, monkeypatch):
    """3. A ref that exists for every dispatch: freeze-commit pushes release/<version>-frozen-<sha10> at the frozen
    commit (refused by name when git refuses), and the record step pushes the evidence commit to it."""
    import inspect
    import subprocess
    r, _calls = _freezing(tmp_path, monkeypatch, [0])
    pushed = []
    monkeypatch.setattr(RC, "git", lambda *a, check=True: pushed.append(a) if a[0] == "push" else {
        "status": "", "rev-parse": COMMIT, "branch": "origin/lane"}.get(a[0], ""))
    with pytest.raises(RC.Owed):
        r.step_freeze_commit()
    assert "(branch release/%s-frozen-%s)" % (VERSION, COMMIT[:10]) in r.step_freeze_commit()
    assert ("push", "-q", "origin", "%s:refs/heads/release/%s-frozen-%s" % (COMMIT, VERSION, COMMIT[:10])) in pushed
    assert r.freeze_branch == "release/%s-frozen-%s" % (VERSION, COMMIT[:10])

    def refused(*a, check=True):
        raise subprocess.CalledProcessError(1, ["git"] + list(a), stderr="! [rejected] (fetch first)")
    monkeypatch.setattr(RC, "git", refused)
    with pytest.raises(RC.Failed, match=r"the freeze branch release/.* was not pushed: ! \[rejected\]"):
        r.push_freeze_branch(COMMIT)
    record = inspect.getsource(RC.Release.record_and_tag)
    assert 'self.repo_git("push", "-q", "origin", "HEAD:refs/heads/%s" % self.freeze_branch)' in record
    dispatch = inspect.getsource(RC.Release.dispatch_release_workflows)
    # (the ref is the freeze branch, refused when it is HEAD, empty or not of the frozen commit, then passed on)
    assert 'ref = self.freeze_branch if self.commit else ""' in dispatch and "ref=ref, commit=self.commit" in dispatch


def test_the_frozen_tree_is_the_frozen_commit_whatever_the_checkout_does(tmp_path, monkeypatch):
    """3. THE FROZEN TREE: a clean worktree of exactly the frozen commit, made by the tool and reused; its evidence
    table seeded from the checkout's (freeze-commit wrote it there); a commit on the checkout's branch while the release
    runs changes nothing in it (2026-12-18: "the checkout is at X, not the frozen Y"); a stray change is restored and
    the table kept; a --refreeze moves it to the new commit. A measurement build has none."""
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]

    def commit(text):
        put(repo / "tools" / "x.sh", text)
        subprocess.run(g + ["add", "-A"], check=True, capture_output=True)
        subprocess.run(g + ["commit", "-q", "-m", text], check=True, capture_output=True)
        return subprocess.run(g + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    put(repo / RC.LATEST_DIR / "verdicts.tsv", "# committed\n")
    frozen = commit("one\n")
    monkeypatch.setattr(RC, "ROOT", repo)
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                      plan=False, refreeze=False))
    r.state["commit"] = frozen
    assert r.repo == repo                                                   # before the tree: the checkout
    put(repo / RC.LATEST_DIR / "verdicts.tsv", "# release run of %s\n" % frozen)
    tree = REAL_ENSURE_TREE(r)
    assert tree == r.tree_path == r.repo and r.repo_git("rev-parse", "HEAD") == frozen
    assert (tree / RC.LATEST_DIR / "verdicts.tsv").read_text() == "# release run of %s\n" % frozen
    later = commit("two\n")                                                 # a tooling commit on the checkout's branch
    put(tree / RC.LATEST_DIR / "verdicts.tsv", "# + this freeze's install rows\n")
    assert REAL_ENSURE_TREE(r) == tree and r.repo_git("rev-parse", "HEAD") == frozen
    assert (tree / "tools" / "x.sh").read_text() == "one\n"
    assert "install rows" in (tree / RC.LATEST_DIR / "verdicts.tsv").read_text()
    (tree / "tools" / "x.sh").write_text("stray\n")
    REAL_ENSURE_TREE(r)
    assert (tree / "tools" / "x.sh").read_text() == "one\n"
    assert "install rows" in (tree / RC.LATEST_DIR / "verdicts.tsv").read_text()
    # (audit w505a) the record step's evidence commit on this freeze's tree (a record retried after its commit) is
    # kept: never moved back to the frozen commit and reseeded, which dropped the admitted columns from the table
    put(tree / RC.LATEST_DIR / "verdicts.tsv", "# + the admitted columns\n")
    put(tree / RC.LATEST_DIR / "release" / "manifest.json", "{}\n")   # THE RELEASE RECORD (verdict_table.py)
    gt = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(gt + ["add", "-A", RC.LATEST_DIR], check=True, capture_output=True)
    subprocess.run(gt + ["commit", "-q", "-m", "Release evidence"], check=True, capture_output=True)
    evidence_commit = r.repo_git("rev-parse", "HEAD")
    assert evidence_commit != frozen
    assert REAL_ENSURE_TREE(r) == tree and r.repo_git("rev-parse", "HEAD") == evidence_commit
    assert "admitted columns" in (tree / RC.LATEST_DIR / "verdicts.tsv").read_text()
    assert RC.Release.evidence_on(tree, frozen, evidence_commit) is True
    assert RC.Release.evidence_on(tree, frozen, later) is False                # a commit of other files: not evidence
    # (audit w501a) the old freeze's install rows (a GPU gate's linked rows among them) go with the tree to the next
    # freeze, judged there by their keys; whatever else the old freeze left untracked goes
    put(tree / RC.LATEST_DIR / RC.VT.INSTALL_TABLE, "# install rows of %s\n" % frozen)
    put(tree / RC.LATEST_DIR / RC.VT.INSTALL_LOGS / "go-cuda.log", "go-cuda\n")
    put(tree / "build" / "stray.txt", "left by the old freeze\n")
    r.refreeze()
    assert r.repo == repo
    r.state["commit"] = later
    assert REAL_ENSURE_TREE(r) == tree and r.repo_git("rev-parse", "HEAD") == later
    assert (tree / "tools" / "x.sh").read_text() == "two\n"
    assert not (tree / "build" / "stray.txt").exists()
    assert (tree / RC.LATEST_DIR / RC.VT.INSTALL_TABLE).read_text() == "# install rows of %s\n" % frozen
    assert (tree / RC.LATEST_DIR / RC.VT.INSTALL_LOGS / "go-cuda.log").is_file()
    assert (tree / RC.LATEST_DIR / "verdicts.tsv").read_text() == "# release run of %s\n" % frozen   # the seed
    assert RC.Candidate.uses_tree is False and RC.Release.uses_tree is True
    subprocess.run(g + ["worktree", "remove", "--force", str(tree)], check=False, capture_output=True)


# ---------------------------------------------------------------- audit w501a (2026-12-18): the carry as an adversary
# Each carry rule has a test that fails if its key ignores one of its inputs, a kept file is trusted unhashed, a part is
# carried onto another GPU or out of a job of other inputs, a red run leaves a green of the same key, or a row or table of
# another commit stands for the release's with something it ran over moved.
def _fake_root(tmp_path, monkeypatch):
    """A tree the keys read their runner files from (Release.repo), with one file of each kind."""
    root = tmp_path / "frozen"
    for f in ("tools/release_core_columns.py", "tools/ops/core_verify_column.sh", "tools/ops/capi_gpu_gate_job.sh",
              "tools/ops/capi_wheel.py", "tools/ops/native_checks_gpu_job.sh", "src/core/verify_references/a.json",
              "python_capi/mojolearn_capi/models/m.onnx", "docs/README.md", "pixi.toml", "pixi.lock"):
        put(root / f, "v1 " + f)
    monkeypatch.setattr(RC.Release, "repo", property(lambda self: root))
    return root


def test_each_carry_key_moves_with_every_input_it_reads(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    root = _fake_root(tmp_path, monkeypatch)

    def keys():
        return dict(cuda=r.column_key("cuda"), hip=r.column_key("hip"), smoke=r.smoke_key("nvidia"),
                    fast=r.fast_key("nvidia"), amd_fast=r.fast_key("amd"))
    base = keys()
    assert all(base.values()) and len(set(base.values())) == len(base)

    def moved(**dist):
        _freeze_files(r, **dist)
        now = keys()
        _freeze_files(r)
        assert keys() == base
        return {k for k in base if now[k] != base[k]}
    assert moved(unit80=b"u2") == {"cuda", "smoke"}                         # its own unit; the wheels' bytes
    # a unit of ANOTHER NVIDIA library (sm_89's, which no column verifies): the wheels' bytes only. A library of
    # another architecture moves no verify key (one verification per vendor, AGENTS.md)
    assert moved(unit89=b"u2") == {"smoke"}
    assert moved(fast80=b"f2") == {"fast", "smoke"}                         # the fast library: never an identical key
    assert moved(shared=b"m2") == set(base)                                 # a shared runtime library: every part
    assert moved(nv_runtime=b"m-nv") == set(base)                           # one name shipped by two wheels: both seen
    assert moved(row80={"serves": "other"}) == {"cuda", "smoke"}            # what columns.json says of the front
    assert moved(units=[{"unit": "trees", "file": "libmojolearn_unit_trees_sm_80_identical.so",
                         "front": "libmojolearn_core_sm_80_identical.so", "serves": ["x"]}]) == {"cuda", "smoke"}

    def touched(f):
        put(root / f, "v2 " + f)
        now = keys()
        put(root / f, "v1 " + f)
        return {k for k in base if now[k] != base[k]}
    assert touched("src/core/verify_references/a.json") == {"cuda", "hip"}   # the references the column compares to
    assert touched("python_capi/mojolearn_capi/models/m.onnx") == {"cuda", "hip"}   # the catalog model (not a .py)
    assert touched("tools/release_core_columns.py") == set(base)            # the box job and the unpack
    assert touched("tools/ops/capi_gpu_gate_job.sh") == {"smoke", "fast", "amd_fast"}
    assert touched("tools/ops/native_checks_gpu_job.sh") == {"fast", "amd_fast"}
    assert touched("docs/README.md") == set()                               # a description: nothing runs again
    r.version = "0.9.3"
    assert all(keys()[k] != base[k] for k in base)                          # never across versions
    # the macOS smoke: its wheel, the modes it imports, the smoke tool
    r.version = VERSION
    put(r.dist("macos") / "SHA256SUMS", "1" * 64 + "  mojolearn-0.9.2-macosx_15_0_arm64.whl\n")
    mac = r.macos_smoke_key()
    r.args.modes = "identical"
    assert r.macos_smoke_key() != mac
    r.args.modes = ""
    put(root / "tools/ops/capi_wheel.py", "v2")
    assert r.macos_smoke_key() != mac


def test_kept_evidence_that_changed_or_ran_on_another_gpu_is_never_carried(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    _fake_box(r, monkeypatch)
    with pytest.raises(RC.Owed):
        r.gate("nvidia")
    r.gate("nvidia")
    key = r.column_key("cuda")
    entry = r.state["carry"]["column:cuda"]
    assert entry["gpu"] == "NVIDIA L40S, 550.54" and entry["report_sha256"] == RC.sha256(entry["report"])
    assert r.carried("column:cuda", key, "gate-nvidia")[0] is not None
    kept = Path(entry["report"])
    text = kept.read_text()
    kept.write_text(text + " ")                                              # edited
    assert r.carried("column:cuda", key, "gate-nvidia")[1].startswith("the kept evidence of column:cuda is gone or")
    kept.unlink()                                                            # deleted
    assert r.carried("column:cuda", key, "gate-nvidia")[0] is None
    kept.write_text(text)
    entry["gpu"] = "NVIDIA A100-SXM4-80GB, 550.54"                           # another GPU model
    assert r.carried("column:cuda", key, "gate-nvidia")[1].startswith("the green column:cuda ran on NVIDIA A100")
    entry["gpu"] = "NVIDIA L40S, 550.54"
    # admit re-hashes what this freeze carried: its report is the kept bytes, the kept bytes are what was kept
    r.refreeze()
    r.state["commit"] = "d" * 40
    _freeze_files(r)
    assert r.gate("nvidia").startswith("carried, no box job")
    assert set(r.state["carried"]) == {"cuda", "smoke:nvidia"} and r.carried_problems() == []
    (r.rel / "reports" / "cuda.json").write_text("{}")
    assert r.carried_problems() == ["cuda: reports/cuda.json is not the carried evidence"]
    r.take_carried("cuda", r.state["carry"]["column:cuda"], key)
    kept.write_text(text + " ")
    assert any("the kept report" in p for p in r.carried_problems())
    with pytest.raises(RC.Failed, match="admit refuses: carried evidence is not what was kept"):
        r.state["steps"]["candidate"] = dict(status="done", line="fixture")
        monkeypatch.setattr(RC.Release, "gated_problems", lambda self: [])
        for c in RC.COLUMNS:
            if not (r.rel / "reports" / ("%s.json" % c)).is_file():
                put(r.rel / "reports" / ("%s.json" % c), evidence(c))
        r.step_admit()


def test_a_gate_job_of_other_inputs_keeps_nothing_and_another_gpu_refuses_a_carried_part(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    box = _fake_box(r, monkeypatch)
    with pytest.raises(RC.Owed):
        r.gate("nvidia")
    envs = box["submitted"][-1][0]
    # the staged sums are pinned on the box
    assert envs["CAPI_SUMS_SHA256"] == r.state["linux_sums_sha256"]
    assert "CAPI_NATIVE_SUMS_SHA256" in envs and "CAPI_FAST_SUMS_SHA256" in envs
    box["inputs"] = "0" * 64
    with pytest.raises(RC.Failed, match="ran the Linux inputs 000000000000, not the staged"):
        r.gate("nvidia")
    assert not r.state.get("carry")
    box.pop("inputs")
    r.gate("nvidia")
    # a later freeze carries cuda (its units unchanged: the changed unit is of another NVIDIA library) into a job on
    # the same pod after a driver update: refused
    r.refreeze()
    r.state["commit"] = "d" * 40
    _freeze_files(r, unit89=b"u2")
    with pytest.raises(RC.Owed, match="runs: smoke; carried: cuda"):
        r.gate("nvidia")
    box["gpu"] = "NVIDIA L40S, 560.10\nhost pod-2\n"
    with pytest.raises(RC.Failed, match="the cuda column was carried from a run on NVIDIA L40S, 550.54, but this "
                                        "freeze's job ran on NVIDIA L40S, 560.10"):
        r.gate("nvidia")
    job = (RC.ROOT / "tools" / "ops" / "capi_gpu_gate_job.sh").read_text()
    assert '[ "$INPUTS" != "$CAPI_SUMS_SHA256" ]' in job and 'echo "inputs: $INPUTS"' in job
    assert "CAPI_NATIVE_SUMS_SHA256" in job and "CAPI_FAST_SUMS_SHA256" in job


def test_a_red_run_drops_the_green_of_its_key_and_the_linux_files_must_be_the_staged_ones(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    box = _fake_box(r, monkeypatch)
    with pytest.raises(RC.Owed):
        r.gate("nvidia")
    r.gate("nvidia")
    assert "column:cuda" in r.state["carry"]
    r.args.redo = "gate-nvidia"
    r.state["steps"].pop("gate-nvidia")
    _fake_box(r, monkeypatch, red=("cuda",))
    with pytest.raises(RC.Owed):
        r.gate("nvidia")
    r.args.redo = ""
    with pytest.raises(RC.Failed, match="red: cuda rc 1"):
        r.gate("nvidia")
    assert "column:cuda" not in r.state["carry"]
    # the Linux files changed on disk after stage-linux: no gate keys one set and runs another
    r.state["steps"].pop("gate-nvidia")
    _linux_dist(r, unit89=b"rebuilt")
    with pytest.raises(RC.Failed, match="the Linux files changed after stage-linux staged them"):
        r.gate("nvidia")
    assert len(box["submitted"]) == 1
    assert any("SHA256SUMS: staged" in c for c in r.staged_changes({}))


def _git_repo(path):
    """A git repository at PATH and a function that commits {file: text} and returns the commit."""
    import subprocess
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    g = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t"]

    def commit(files):
        for f, text in files.items():
            put(path / f, text)
        subprocess.run(g + ["add", "-A", "--", ".", ":(exclude)docs/tests"], check=True, capture_output=True)
        subprocess.run(g + ["commit", "-q", "-m", "x"], check=True, capture_output=True)
        return subprocess.run(g + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    return commit


def test_an_install_row_of_another_commit_counts_only_when_nothing_it_ran_over_moved(tmp_path):
    VT = RC.VT
    repo = tmp_path / "repo"
    commit = _git_repo(repo)
    c1 = commit({"go/mojolearn/x.go": "package mojolearn\n", "docs/a.md": "a\n", "tools/ops/capi_gpu_gate_job.sh": "1\n",
                 "adapters/select/mojolearn_select.c": "#define SEL_LINKED_AMD 1\n"})
    art = "a" * 64
    names = VT.linked_names(repo, "cuda")
    blobs = VT.tree_blobs(repo, c1)
    rows = {("install", n): dict(kind="install", name=n, verdict="passed", key=VT.install_key(blobs, n, art),
                                 ran_sha=c1, ran_date="2026-12-18", job="nvc1-1", seconds="1",
                                 log="logs/install/%s.log" % n, detail="x") for n in names}
    VT.write_table(repo / VT.LATEST, rows, VT.INSTALL_TABLE, sha=c1, column="install")

    def gate(sha):
        return VT.install_gate(repo, sha, art, linked=("cuda",), languages=False)
    assert gate(c1) == []
    c2 = commit({"docs/a.md": "b\n"})                                       # a description: the rows stand for c2
    assert gate(c2) == []
    # (lane w506: "freeze the shipped bytes, not a commit") the toolbox and brew rows are carried by the same rule: their
    # keys hold the archives and wheels they ran over, so a commit that moved none of what they ran over keeps them
    one = rows[("install", names[0])]
    for carried in ("brew", "mltbx"):
        assert VT.install_carry(repo, c2, one, carried, VT.tree_blobs(repo, c2)) == ""
    assert all("the checkout is at %s, not the release's commit" % c2[:12] in p for p in gate("e" * 40))
    c3 = commit({"tools/ops/capi_gpu_gate_job.sh": "2\n"})                 # what ran them moved: stale for c3
    assert gate(c3) and all("not carried: 1 files it ran over moved since (tools/ops/capi_gpu_gate_job.sh)" in p
                            for p in gate(c3))
    for carried in ("brew", "mltbx"):
        assert "1 files it ran over moved since" in VT.install_carry(repo, c3, one, carried, VT.tree_blobs(repo, c3))
    c4 = commit({"tools/ops/capi_gpu_gate_job.sh": "1\n", "go/mojolearn/x.go": "package mojolearn // 2\n"})
    assert [p.split(":")[0] for p in gate(c4)] == ["install go-cuda"] and "stale" in gate(c4)[0]
    assert VT.install_carry(repo, c4, rows[("install", names[0])], "bound-hip", blobs).endswith(
        "never carried from another commit")


def test_a_device_table_of_another_commit_counts_only_when_no_file_a_device_check_reads_moved(tmp_path):
    """(lane w506) carry_device_table: the rule of the fast table for an `identical` device column."""
    VT = RC.VT
    repo = tmp_path / "repo"
    commit = _git_repo(repo)
    c1 = commit({"src/a.mojo": "1\n", "docs/a.md": "a\n", "tests/native/x_check.mojo": "1\n"})
    rows = {("native", "x_check"): dict(kind="native", name="x_check", verdict="passed", key="k" * 64, ran_sha=c1,
                                        ran_date="2026-12-19", job="nvc1-1", seconds="1", log="logs/sm_89/x.log",
                                        detail="x")}
    VT.write_table(repo / VT.LATEST, rows, VT.column_table("sm_89"), sha=c1, column="sm_89")
    c2 = commit({"docs/a.md": "b\n"})                                        # a description: the table stands for c2
    assert "not the carried run's" in VT.carry_device_table(repo, c2, "sm_89", "f" * 40)
    assert VT.carry_device_table(repo, c2, "sm_89", c1) == ""
    head, kept = VT.read_table(repo / VT.LATEST, VT.column_table("sm_89"))
    assert head["sha"] == c2 and head["carried_from"] == c1 and kept[("native", "x_check")]["ran_sha"] == c1
    assert VT.carry_device_table(repo, c2, "sm_89", c1) == ""                 # already this commit's
    c3 = commit({"tests/native/x_check.mojo": "2\n"})                        # a check program moved: the job runs
    assert "1 files a device check reads moved since" in VT.carry_device_table(repo, c3, "sm_89", c2)
    assert VT.read_table(repo / VT.LATEST, VT.column_table("sm_89"))[0]["sha"] == c2
    assert "is a fast column" in VT.carry_device_table(repo, c3, "sm_80_fast", c2)


def test_a_fast_table_of_another_commit_counts_only_when_no_source_a_fast_check_reads_moved(tmp_path, monkeypatch):
    VT = RC.VT
    repo = tmp_path / "repo"
    commit = _git_repo(repo)
    c1 = commit({"src/core/a.mojo": "a\n", "tests/native/t.mojo": "t\n", "docs/a.md": "a\n", "go/x.go": "x\n",
                 "tools/release_capi.py": "1\n", "tools/ops/check_tiers.py": "1\n"})
    column = "sm_80_fast"
    rows = {("native", "t"): dict(kind="native", name="t", verdict="passed", key="k" * 8, ran_sha=c1,
                                  ran_date="2026-12-18", job="nvc1-1", seconds="1", log="logs/sm_80_fast/t.log",
                                  detail="x")}

    def table(sha, verdict="passed"):
        VT.write_table(repo / VT.LATEST, {k: dict(v, verdict=verdict) for k, v in rows.items()},
                       VT.column_table(column), sha=sha, column=column, gpu="NVIDIA_L40S", driver="550.54")
    table(c1)
    c2 = commit({"docs/a.md": "b\n", "go/x.go": "y\n", "tools/release_capi.py": "2\n"})   # nothing a fast check reads
    assert VT.carry_fast_table(repo, c2, column, c1) == ""
    head, kept = VT.read_table(repo / VT.LATEST, VT.column_table(column))
    assert head["sha"] == c2 and head["carried_from"] == c1 and head["gpu"] == "NVIDIA_L40S"
    assert kept[("native", "t")]["ran_sha"] == c1                            # rows kept as they ran
    for files in ({"tests/native/t.mojo": "t2\n"}, {"src/core/a.mojo": "a2\n"}, {"tools/ops/check_tiers.py": "2\n"}):
        table(c1)
        c = commit(files)
        assert "files a fast check reads moved since %s" % c1[:12] in VT.carry_fast_table(repo, c, column, c1)
        assert VT.read_table(repo / VT.LATEST, VT.column_table(column))[0]["sha"] == c1   # nothing written
    table(c1, verdict="failed")
    assert VT.carry_fast_table(repo, c2, column, c1).startswith("1 rows are not passed")
    table(c1)
    assert VT.carry_fast_table(repo, c2, column, "f" * 40).startswith("the table is of")
    assert VT.carry_fast_table(repo, c2, "sm_80_identical", c1).endswith("is not a fast column")


def test_linked_rows_of_an_earlier_commit_need_their_recorded_gate_on_the_vendors_gpu(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    monkeypatch.undo()
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    root = _fake_root(tmp_path, monkeypatch)
    rows = {("install", "go-cuda"): dict(kind="install", name="go-cuda", verdict="passed", key="k", ran_sha="b" * 40,
                                         ran_date="d", job="j", seconds="1", log="l", detail="x")}
    RC.VT.write_table(root / RC.LATEST_DIR, rows, RC.VT.INSTALL_TABLE, sha="b" * 40, column="install")
    assert r.linked_carry("nvidia")[0].startswith("the linked rows of bbbbbbbbbbbb were not recorded by a gate")
    r.state["carry"] = {"linked:nvidia": dict(key="b" * 40, version=VERSION, gpu="NVIDIA A100, 550.54")}
    assert "not the nvidia gate's L40S" in r.linked_carry("nvidia")[0]
    r.state["carry"]["linked:nvidia"]["gpu"] = "NVIDIA L40S, 550.54"
    assert r.linked_carry("nvidia") == [] and r.linked_carry("amd") == []
    r.state["carry"]["linked:nvidia"]["version"] = "0.9.1"
    assert r.linked_carry("nvidia")


def test_the_laptop_compile_names_the_checkouts_pinned_mojo_and_never_links_its_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                      plan=False, refreeze=False))
    root = _fake_root(tmp_path, monkeypatch)
    for f in ("pixi.toml", "pixi.lock"):
        (root / f).write_bytes((RC.ROOT / f).read_bytes())
    args = r.mojo_compiler()
    assert args[0] == "--mojo" and "pixi run --frozen --manifest-path '%s' mojo" % (RC.ROOT / "pixi.toml") in \
        Path(args[1]).read_text()
    (root / "pixi.lock").write_text("another lock\n")
    assert r.mojo_compiler() == []                                           # the tree's own pinned toolchain
    assert not hasattr(RC.Release, "link_pixi")
    assert "*self.mojo_compiler()" in inspect_source(RC.Release.step_build_macos)


def inspect_source(fn):
    import inspect
    return inspect.getsource(fn)


# ---------------------------------------------------------------- lane w505: the four tooling lanes wired together
# (the NEEDS of w501-w504 and their audits, landed on lane/next-release; nothing here touches a network, a box, a real
# evidence directory or a real credential: every external command is a stub, every directory is the test's)
def _release(tmp_path, monkeypatch, **args):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    base = dict(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="", plan=False, refreeze=False,
                record_all=False, crates=False, fast_pass=False)
    base.update(args)
    return RC.Release(argparse.Namespace(**base))


def test_the_records_map_is_a_0600_file_given_to_the_cpu_build_and_removed_after_the_submit(tmp_path, monkeypatch):
    import os
    import stat
    import column_records as RECORDS
    monkeypatch.setattr(RC.Release, "records_map", REAL_RECORDS_MAP)
    asked = []
    monkeypatch.setattr(RECORDS, "map_text", lambda version, columns, library_sha=None, **kw: asked.append(
        (version, list(columns), dict(library_sha or {}))) or "#format\t%s\nversion\t%s\n" % (RECORDS.MAP_FORMAT, version))
    r = _release(tmp_path, monkeypatch)
    r.state["commit"] = COMMIT
    seen = []

    def run(cmd, log, env=None, check=True, cwd=None):
        cmd = [str(c) for c in cmd]
        if "--records-r2" in cmd:
            path = Path(cmd[cmd.index("--records-r2") + 1])
            seen.append((path, stat.S_IMODE(os.stat(path).st_mode), path.read_text()))
        else:
            seen.append((None, None, None))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("queued cpc1-0007 on cpc1 (tools/box_persist.py fetch --tag cpuchk-7)\n")
        return 0
    monkeypatch.setattr(RC, "run", run)
    with pytest.raises(RC.Owed, match="build submitted as cpc1-0007"):
        r.step_build_linux()
    path, mode, text = seen[0]
    assert path is not None and mode == 0o600 and text.startswith("#format\t" + RECORDS.MAP_FORMAT)
    assert not path.exists() and not path.parent.exists()                    # removed once the submit returned
    assert asked == [(VERSION, ["cpu"], {})]
    # no credentials or a failed listing: no map, the build is submitted with the box's own priors
    monkeypatch.setattr(RECORDS, "map_text", lambda *a, **k: (_ for _ in ()).throw(OSError("no R2 credentials file")))
    r.state["steps"].pop("build-linux")
    with pytest.raises(RC.Owed):
        r.step_build_linux()
    assert seen[-1] == (None, None, None)
    # a measurement build never asks for a map
    c = RC.Candidate(argparse.Namespace(commit=COMMIT, modes="", macos_libs="", publish=None, only="build-linux",
                                        redo="", plan=False, refreeze=False, record_all=False, version=""))
    with c.records_map(["cpu"]) as got:
        assert got is None


def test_the_gate_hands_the_records_map_of_the_columns_that_run_and_never_a_url_in_its_env(tmp_path, monkeypatch):
    import column_records as RECORDS
    r = _gate_release(tmp_path, monkeypatch)
    box = _fake_box(r, monkeypatch)
    monkeypatch.setattr(RC.Release, "records_map", REAL_RECORDS_MAP)
    asked = []
    monkeypatch.setattr(RECORDS, "map_text", lambda version, columns, library_sha=None, **kw: asked.append(
        (list(columns), dict(library_sha or {}))) or "#format\t%s\n" % RECORDS.MAP_FORMAT)
    inner = RC.run
    maps = []

    def spy(cmd, log, **kw):
        words = [str(c) for c in cmd]
        if "--records-r2" in words:
            maps.append(Path(words[words.index("--records-r2") + 1]))
            assert maps[-1].is_file()                                       # there while the submit runs
        return inner(cmd, log, **kw)
    monkeypatch.setattr(RC, "run", spy)
    for vendor, cols in (("nvidia", ["cuda"]), ("amd", ["hip"])):
        with pytest.raises(RC.Owed, match="submitted"):
            r.gate(vendor)
        assert asked[-1] == (cols, {c: r.library_sha(RC.COLUMNS[c][1]) for c in cols})
        assert not maps[-1].exists()                                        # removed after the submit
        envs = box["submitted"][-1][0]
        assert "CORE_RECORDS_R2" not in envs and not any("http" in v for v in envs.values())
    assert len(maps) == 2


def test_the_gate_box_names_its_gpu_driver_on_both_vendors(tmp_path):
    # (audit w505a) the one-driver rule of a gate with no job compares the words of box.txt: the driver is in them on
    # NVIDIA (nvidia-smi driver_version) and on AMD (rocm-smi --showdriverversion; --showproductname names none)
    job = (RC.ROOT / "tools" / "ops" / "capi_gpu_gate_job.sh").read_text()
    assert "nvidia-smi --query-gpu=name,driver_version" in job and "rocm-smi --showdriverversion" in job
    one = put(tmp_path / "a" / "box.txt", "GPU[0] : Card Series: AMD Instinct MI300X\nDriver version: 6.8.5\nhost a\n")
    two = put(tmp_path / "b" / "box.txt", "GPU[0] : Card Series: AMD Instinct MI300X\nDriver version: 6.10.1\nhost b\n")
    assert RC.Release.gate_gpu(one.parent) != RC.Release.gate_gpu(two.parent)
    assert "6.8.5" in RC.Release.gate_gpu(one.parent) and "host" not in RC.Release.gate_gpu(one.parent)


def test_a_gate_whose_carried_parts_ran_on_two_drivers_runs_every_part(tmp_path, monkeypatch):
    """(w501a's open doubt, decided) with no job, nothing reads the box's driver now: a gate's parts are carried
    together only when they all ran on one model and driver, which the line states; else every part runs on one."""
    r = _gate_release(tmp_path, monkeypatch)
    box = _fake_box(r, monkeypatch)
    with pytest.raises(RC.Owed):
        r.gate("nvidia")
    r.gate("nvidia")
    r.refreeze()
    r.state["commit"] = "d" * 40
    _freeze_files(r)
    assert r.gate("nvidia").endswith("every part ran on NVIDIA L40S, 550.54")
    r.refreeze()
    r.state["commit"] = "e" * 40
    _freeze_files(r)
    r.state["carry"]["smoke:nvidia"]["gpu"] = "NVIDIA L40S, 560.10"
    with pytest.raises(RC.Owed, match=r"runs: cuda, smoke, linked, fast, devices; carried: nothing: the carried parts ran "
                                      r"on 2 GPUs or drivers"):
        r.gate("nvidia")
    envs = box["submitted"][-1][0]
    assert envs["CORE_COLUMNS"] == "cuda" and "CAPI_SMOKE" not in envs and envs["CAPI_INSTALL_LINKED"] == "1"


def test_the_verify_smoke_is_dispatched_on_the_freeze_branch_never_a_detached_head(tmp_path, monkeypatch):
    r = fake_build(tmp_path, monkeypatch, evidence("cpu"))
    r.state.pop("commit")
    with pytest.raises(RC.Failed, match="never a detached HEAD"):
        r.dispatch_release_workflows({})
    assert r.sent == []


def test_the_apple_build_runs_in_the_background_and_is_read_by_its_status(tmp_path, monkeypatch):
    import os
    r = _release(tmp_path, monkeypatch)
    r.state["commit"] = COMMIT
    started = []
    monkeypatch.setattr(RC.subprocess, "Popen", lambda argv, **kw: started.append((argv, kw)))
    lock = tmp_path / "apple.lock"
    monkeypatch.setenv("APPLE_RELEASE_LOCK", str(lock))
    monkeypatch.setattr(RC.sys, "platform", "linux")
    with pytest.raises(RC.Owed, match="built on the Mac"):                   # never off this Mac
        r.apple_libs()
    assert started == []
    monkeypatch.setattr(RC.sys, "platform", "darwin")
    out = r.rel / "apple"
    with pytest.raises(RC.Owed, match="started in the background"):
        r.apple_libs()
    assert started[0][0] == ["bash", RC.APPLE_BUILD, COMMIT, str(out)] and started[0][1]["start_new_session"]
    # (audit w505a) the tool's own Mac GPU check is left out: the one Metal verify is smoke-macos's (shipped bytes)
    assert started[0][1]["env"]["APPLE_RELEASE_CHECK"] == "0"
    tool = (RC.ROOT / RC.APPLE_BUILD).read_text()
    assert '[ "$t $m" = "metal identical" ] && [ "${APPLE_RELEASE_CHECK:-1}" = 0 ]' in tool
    assert r.state["steps"]["build-macos"]["apple_commit"] == COMMIT and "apple_commit" in RC.KEPT
    lock.mkdir()
    (lock / "pid").write_text(str(os.getpid()))
    with pytest.raises(RC.Owed, match="is running"):                         # no status yet, its process alive
        r.apple_libs()
    (out / "status").write_text("building metal identical\n")
    with pytest.raises(RC.Owed, match="building metal identical"):
        r.apple_libs()
    (lock / "pid").unlink()
    with pytest.raises(RC.Failed, match="stopped without a status"):
        r.apple_libs()
    (out / "status").write_text("FAILED: interrupted during metal fast\n")
    with pytest.raises(RC.Failed, match="FAILED: interrupted during metal fast"):
        r.apple_libs()
    libs = put(tmp_path / "libs" / "libmojolearn_core.dylib", "x").parent
    (out / "macos-libs.txt").write_text(str(libs) + "\n")
    (out / "status").write_text("done %s 10:00Z: %s\n" % (COMMIT[:12], libs))
    assert r.apple_libs() == str(libs) and len(started) == 1                # read, never started twice
    (out / "status").write_text("done %s 10:00Z: %s\n" % ("d" * 12, libs))   # another commit's: not this one's
    with pytest.raises(RC.Failed, match="stopped without a status"):
        r.apple_libs()
    # (audit w505a) refused at its start by another Apple build's lock (no status written): never read as running
    (out / "status").unlink()
    (out / "apple-build.log").write_text("apple_release_build: another Apple build (pid %d) holds %s: one heavy job "
                                         "at a time on this Mac\n" % (os.getpid(), lock))
    (lock / "pid").write_text(str(os.getpid()))
    with pytest.raises(RC.Failed, match="did not start: another Apple build .* held the lock"):
        r.apple_libs()


def test_the_toolbox_is_dispatched_with_a_token_and_read_by_it(tmp_path, monkeypatch):
    import json as _json
    r = _release(tmp_path, monkeypatch)
    r.state["commit"] = COMMIT
    r.rel.mkdir(parents=True)
    r.repo_git = lambda *a, **k: COMMIT
    calls, listed, written = [], [], []

    def run(cmd, log, env=None, check=True, cwd=None):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(_json.dumps(listed[-1]) if cmd[:3] == ["gh", "run", "list"] else "")
        if cmd[:3] == ["gh", "run", "download"]:
            put(Path(cmd[-1]) / "rc" / "mltbx", "0")
        return 0
    monkeypatch.setattr(RC, "run", run)
    # (ran_at: the commit the toolbox was made at when a --retool moved the checks commit; "" here, they are one)
    monkeypatch.setattr(RC.VT, "write_install", lambda repo, run_dir, job="laptop", unit="", ran_at="": written.append(
        (Path(run_dir).name, job, unit)) or (0, "ok"))
    with pytest.raises(RC.Owed, match="candidate's gate-inputs tag is not sealed"):
        r.step_toolbox()
    r.state["steps"]["candidate"] = dict(status="done", line="fixture")
    with pytest.raises(RC.Owed, match="dispatched on %s" % r.gate_tag):
        r.step_toolbox()
    dispatch = calls[-1]
    token = r.state["steps"]["toolbox"]["token"]
    assert dispatch[:4] == ["gh", "workflow", "run", RC.TOOLBOX_WORKFLOW] and len(token) == 12
    assert dispatch[dispatch.index("--ref") + 1] == r.gate_tag and "tag=" + r.gate_tag in dispatch
    assert "token=" + token in dispatch and "trial=true" not in dispatch
    title = "matlab-toolbox %s R2024b %s" % (r.gate_tag, token)
    # (audit w505a) the run's jobs: every macOS leg passed
    jobs = [dict(id=1, name="mex and tests (glnxa64)", conclusion="success"),
            dict(id=2, name="mex and tests (maca64)", conclusion="success"),
            dict(id=3, name="install into a clean MATLAB (maca64)", conclusion="success")]
    notes = {}
    r.github = lambda endpoint, *a: ({"jobs": jobs} if endpoint.startswith("actions/runs/77/jobs")
                                     else notes.get(endpoint, []))
    for runs, raises, match in (
            ([], RC.Owed, "is not listed yet"),
            ([dict(databaseId=70, displayTitle="matlab-toolbox %s R2024b other0000000" % r.gate_tag,
                   status="completed", conclusion="success")], RC.Owed, "is not listed yet"),
            ([dict(databaseId=77, displayTitle=title, status="in_progress")], RC.Owed, "run 77 is in_progress"),
            ([dict(databaseId=77, displayTitle=title, status="completed", conclusion="failure")], RC.Failed,
             "run 77 ended failure"),
            ([dict(databaseId=77, displayTitle=title, status="completed", conclusion="success")] * 2, RC.Failed,
             "2 matlab-toolbox.yml runs carry the token")):
        listed.append(runs)
        with pytest.raises(raises, match=match):
            r.step_toolbox()
    assert sum(c[:3] == ["gh", "workflow", "run"] for c in calls) == 1   # dispatched once
    listed.append([dict(databaseId=77, displayTitle=title, status="completed", conclusion="success")])
    assert "run 77 green;" in r.step_toolbox()
    assert written == [("mltbx-result-77", "gh-77", RC.VT.MLTBX)]
    assert "token" in RC.KEPT and "reruns" in RC.KEPT
    # (audit w505a) A macOS JOB NO HOSTED RUNNER TOOK is rerun (with its dependents), never taken as a Linux-only
    # toolbox; after TOOLBOX_RERUNS reruns, or for any other macOS failure, the step FAILS; --toolbox-linux-only accepts
    written.clear()
    jobs[1] = dict(id=2, name="mex and tests (maca64)", conclusion="cancelled")
    jobs[2] = dict(id=3, name="install into a clean MATLAB (maca64)", conclusion="skipped")
    notes["check-runs/2/annotations"] = [dict(message="The job was not acquired by Runner of type hosted even after "
                                                      "multiple attempts")]
    notes["check-runs/3/annotations"] = [dict(message="The job was not acquired by Runner of type hosted")]
    for n in range(1, RC.TOOLBOX_RERUNS + 1):
        with pytest.raises(RC.Owed, match=r"macOS job mex and tests \(maca64\) rerun with its dependents \(%d of" % n):
            r.step_toolbox()
        assert calls[-1][:4] == ["gh", "run", "rerun", "77"] and calls[-1][calls[-1].index("--job") + 1] == "2"
        r.state["steps"]["toolbox"] = dict(r.state["steps"]["toolbox"])     # (go() keeps the KEPT keys)
    with pytest.raises(RC.Failed, match="would carry Linux only.*--toolbox-linux-only"):
        r.step_toolbox()
    assert written == []
    notes.clear()                                                         # a macOS failure of its own: no rerun
    r.state["steps"]["toolbox"]["reruns"] = 0
    n = len(calls)
    with pytest.raises(RC.Failed, match=r"mex and tests \(maca64\) cancelled.*Linux only"):
        r.step_toolbox()
    assert not any(c[:3] == ["gh", "run", "rerun"] for c in calls[n:])
    r.args.toolbox_linux_only = True
    assert "LINUX ONLY, accepted by --toolbox-linux-only" in r.step_toolbox()
    assert written == [("mltbx-result-77", "gh-77", RC.VT.MLTBX)]
    # a run that ended RED only because no hosted runner took its macOS job is rerun (even with the flag: a red run
    # is never published); a red Linux job fails it
    listed.append([dict(databaseId=77, displayTitle=title, status="completed", conclusion="failure")])
    notes["check-runs/2/annotations"] = [dict(message="The job was not acquired by Runner of type hosted")]
    notes["check-runs/3/annotations"] = [dict(message="The job was not acquired by Runner of type hosted")]
    with pytest.raises(RC.Owed, match=r"rerun with its dependents \(1 of"):
        r.step_toolbox()
    jobs[0] = dict(id=1, name="mex and tests (glnxa64)", conclusion="failure")
    with pytest.raises(RC.Failed, match="run 77 ended failure"):
        r.step_toolbox()


def test_main_moves_fast_forward_only_from_the_record_step(tmp_path, monkeypatch):
    import subprocess
    r = _release(tmp_path, monkeypatch, publish="pypi")
    r.state["commit"] = COMMIT
    # (audit w505a) the frozen tree's HEAD is NOT what main moves to: a rerun's ensure_tree moves the tree back to the
    # frozen commit; main goes to the evidence commit the record step's receipt names
    r.repo_git = lambda *a, **k: COMMIT
    pushes, refuse, ancestry = [], [], []

    def fake_git(*a, check=True):
        if a[:1] == ("push",):
            pushes.append(a)
            if refuse:
                raise subprocess.CalledProcessError(1, "git", stderr=" ! [rejected] main (non-fast-forward)")
        if a[:1] == ("ls-remote",):
            return "%s\trefs/heads/%s" % ("f" * 40, r.freeze_branch)
        return ""
    monkeypatch.setattr(RC, "git", fake_git)
    real_run = subprocess.run
    held = []      # origin's main holds the evidence commit (merged by hand)
    monkeypatch.setattr(RC.subprocess, "run", lambda cmd, *a, **k: ancestry.append(cmd) or argparse.Namespace(
        returncode=0 if cmd[-1] != "refs/remotes/origin/main" or held else 1) if "merge-base" in cmd
        else real_run(cmd, *a, **k))
    with pytest.raises(RC.Failed, match="main was NOT moved"):            # no receipt, no remote tip: nothing moves
        monkeypatch.setattr(RC, "git", lambda *a, check=True: "")
        r.move_main()
    monkeypatch.setattr(RC, "git", fake_git)
    assert r.move_main().startswith("main fast-forwarded to ffffffffffff")   # the freeze branch's tip on origin
    assert ancestry[-1][-2:] == [COMMIT, "f" * 40]
    r.state.pop("main_moved")
    r.state["tags_pushed"] = dict(commit=COMMIT, tag=r.candidate_tag, summary="s", evidence="e" * 40)
    refuse.append(1)
    with pytest.raises(RC.Owed, match=r"main was NOT moved.*non-fast-forward.*never a force push"):
        r.move_main()
    assert "main_moved" not in r.state
    refuse.clear()
    assert r.move_main().startswith("main fast-forwarded to eeeeeeeeeeee")
    assert pushes[-1] == ("push", "-q", "origin", "%s:refs/heads/main" % ("e" * 40))
    assert all("--force" not in p and "-f" not in p and not any(str(w).startswith("+") for w in p) for p in pushes)
    n = len(pushes)
    assert "main at eeeeeeeeeeee" in r.move_main() and len(pushes) == n     # recorded: never pushed again
    # (audit w505a) the hand merge the refusal asks for: origin's main then holds the evidence commit, a push of it
    # is refused (it would move main back), and the step takes main as moved instead of staying owed for ever
    r.state.pop("main_moved")
    refuse.append(1)
    held.append(1)
    assert r.move_main().startswith("main already holds the evidence commit eeeeeeeeeeee")
    assert r.state["main_moved"]["merged"] is True
    # nothing else in the tool moves main
    src = RC.source()
    assert src.count(':refs/heads/main"') == 1 and src.index(':refs/heads/main"') > src.index("    def move_main(self):")
    assert "self.move_main()" in inspect_source(RC.Release.step_record)


def test_the_preflight_names_every_step_and_refuses_main_and_a_detached_head(tmp_path, monkeypatch):
    branch = []
    monkeypatch.setattr(RC, "git", lambda *a, check=True: branch[-1] if a[:2] == ("rev-parse", "--abbrev-ref") else "")
    for name, ok, words in (("main", False, "the checkout is on main"), ("HEAD", False, "detached HEAD"),
                            ("lane/next-release", True, "on branch lane/next-release")):
        branch.append(name)
        rows = RC.preflight(VERSION)
        assert [s for s, _ok, _line in rows] == list(RC.STEPS)
        got = dict((s, (o, line)) for s, o, line in rows)
        assert got["freeze-commit"][0] is ok and words in got["freeze-commit"][1]
    assert got["toolbox"][0] is True                                         # the workflow takes the token
    # (lane w525) the CPU columns' workflow takes every input the step passes (gh on PATH is the machine's)
    assert "cpu-column.yml" in got["cpu-runners"][1] and "missing column" not in got["cpu-runners"][1]
    assert "the token in its run-name" not in got["cpu-runners"][1]
    assert got["crates"] == (True, "not asked (--crates)")
    assert got["freeze-version"][0] is True and "go/mojolearn/v%s" % VERSION in got["freeze-version"][1]
    assert RC.preflight("0.9")[0][1] is False
    # a red row stops the run before the first step that submits anything, naming it
    r = _release(tmp_path, monkeypatch)
    monkeypatch.setattr(RC, "preflight", lambda version, fast_pass=False, crates=False: [
        ("build-macos", False, "the Apple libraries are built on this Mac only"), ("audit", True, "ok")])
    assert r.preflight_ok("freeze-commit") is False
    st = r.state["steps"]["freeze-commit"]
    assert st["status"] == "failed" and st["line"] == "the preflight: build-macos: the Apple libraries are built on " \
                                                       "this Mac only"
    import release_rehearsal as RR
    assert hasattr(RC, "preflight") and hasattr(RC.Release, "gate_env")   # the rehearsal's two hooks exist
    assert RR.workflow_inputs()["matlab-toolbox.yml"] == {"tag", "trial", "token"}


def test_the_fast_pass_runs_before_the_freeze_on_the_release_runs_cpu_job(tmp_path, monkeypatch):
    r = _release(tmp_path, monkeypatch)
    assert r.step_fast_pass().startswith("skipped (no --fast-pass")
    r = _release(tmp_path, monkeypatch, fast_pass=True)
    r.commit_version = lambda: COMMIT
    tiers = []

    def release_tier(head, columns):
        tiers.append(head)
        r.state["release_tier"] = dict(commit=head, job="cpc1-0042", tag="cpuchk-42")
        return "green"
    r.release_tier = release_tier
    answers = {"nvidia": (0, "fast_pass: nvidia sm_80_fast: checks: 3  passed: 3  failed: 0  missing: 0  reused: 0\n"),
               "amd": (1, "fast_pass: gfx942_fast-pass-amd has no SUMMARY.md yet (still running, or cut short)\n")}
    calls = []

    def run(cmd, log, env=None, check=True, cwd=None):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        log.parent.mkdir(parents=True, exist_ok=True)
        assert env.get("MOJOLEARN_ORCHESTRATOR") == "1" and cmd[:2] == ["bash", RC.FAST_PASS_TOOL]
        if cmd[2] == "submit":
            log.write_text("fast_pass: programs ...\n%s\n" % ("nvc1-0003" if cmd[3] == "nvidia" else
                                                             "fast-pass-amd-cccccccccccc-20261218T120000Z-abcdef"))
            return 0
        rc, text = answers[cmd[3]]
        log.write_text(text)
        return rc
    monkeypatch.setattr(RC, "run", run)
    with pytest.raises(RC.Owed, match="the fast pass of cccccccccccc submitted"):
        r.step_fast_pass()
    assert tiers == [COMMIT]
    submits = [c for c in calls if c[2] == "submit"]
    assert [c[3] for c in submits] == ["amd", "nvidia"] or [c[3] for c in submits] == ["nvidia", "amd"]
    assert all(c[4:] == [COMMIT, "--cpu-tag", "cpuchk-42"] for c in submits)
    # freeze-commit waits for it
    with pytest.raises(RC.Owed, match="the fast pass of cccccccccccc is not green yet"):
        r.step_freeze_commit()
    with pytest.raises(RC.Owed, match="still running: amd fast-pass-amd-"):
        r.step_fast_pass()
    answers["amd"] = (0, "fast_pass: amd gfx942_fast: checks: 2  passed: 1  failed: 1  missing: 0  reused: 0\n")
    with pytest.raises(RC.Failed, match="the fast pass on amd .* is red"):
        r.step_fast_pass()
    answers["amd"] = (0, "fast_pass: amd gfx942_fast: checks: 2  passed: 2  failed: 0  missing: 0  reused: 1\n")
    line = r.step_fast_pass()
    assert line.startswith("green at cccccccccccc: amd checks: 2") and r.state["fast_pass"]["status"] == "green"
    assert "store_keys" not in r.state["fast_pass"]   # (lane w506: a pass's rows never count at a gate)
    n = len(calls)
    assert r.step_fast_pass() == line and len(calls) == n                  # green: nothing run again
    # (audit w505a) --redo fast-pass submits the pass again (once per run), never re-reads the old jobs
    r.args.redo = "fast-pass"
    with pytest.raises(RC.Owed, match="the fast pass of cccccccccccc submitted"):
        r.step_fast_pass()
    assert sum(c[2] == "submit" for c in calls[n:]) == 2
    m = len(calls)
    assert r.step_fast_pass().startswith("green at")                       # the same run reads, never resubmits
    assert not any(c[2] == "submit" for c in calls[m:])
    r.args.redo = ""
    # the release run of a fast pass is submitted with --fast-pass
    assert '(["--fast-pass"] if self.fast_pass_asked else [])' in inspect_source(RC.Release.release_tier)


def test_a_downloaded_sha256sums_other_than_the_staged_one_is_refused_before_anything_is_unpacked(tmp_path,
                                                                                                   monkeypatch):
    sums = put(tmp_path / "SHA256SUMS", "%s  %s\n" % ("a" * 64, CORE_W))
    assert CC.sums_refusal(sums, "") == "" and CC.sums_refusal(sums, RC.sha256(sums)) == ""
    assert "not the staged %s (CAPI_SUMS_SHA256)" % ("0" * 16) in CC.sums_refusal(sums, "0" * 64)
    fetched = []

    def fetch(url, dest):
        fetched.append(url)
        Path(dest).write_text(sums.read_text())
        return dest
    monkeypatch.setattr(CC, "fetch", fetch)
    monkeypatch.setenv("CAPI_SUMS_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="nothing is unpacked and no column runs"):
        CC.candidate_libs("gate-linux-x", "o/r", tmp_path / "work")
    assert [u.rsplit("/", 1)[1] for u in fetched] == ["SHA256SUMS"]          # no wheel fetched


def test_the_release_build_keeps_each_fast_targets_program_keys(tmp_path, monkeypatch):
    r = _release(tmp_path, monkeypatch)
    r.state["commit"] = COMMIT
    made = tmp_path / "fetched" / "box-out" / RC.FAST_DIR
    names = ["fast-checks-%s.tar.gz" % t for t in RC.VT.CT.FAST_TARGETS]
    for n in names:
        put(made / n, n)
    put(made / RC.FAST_SUMS, "".join("%s  %s\n" % (RC.sha256(made / n), n) for n in names))
    put(made / "sm_80" / "logs" / "set-key.json", {"checks": {"t": "p1"}, "names": ["t"]})
    line = r.release_fast("cpc1-1", tmp_path / "fetched")
    assert "program keys of sm_80" in line and "store keys" not in line
    assert r.state["fast_programs"] == {"sm_80": {"checks": {"t": "p1"}, "names": ["t"]}}
    # (lane w506) the release keeps no library store keys: no gate carries a row of the pre-freeze pass. The release
    # build writes none; the CPU box's job writes its own (store-keys/) for the laptop's plan before a rent
    # (tools/ops/round_explain.sh, tools/tests/test_incremental_round.py), and nothing of the release tool reads them
    assert "release_store_keys" not in r.state and "release_store_keys" not in RC.PER_FREEZE
    ops = RC.ROOT / "tools" / "ops"
    assert "store-keys" not in (ops / "capi_release_build_job.sh").read_text()
    assert '"$RES/store-keys/host-identical.json"' in (ops / "cpu_box_checks_job.sh").read_text()
    for source in [RC.ROOT / "tools" / "release_capi.py", *sorted((RC.ROOT / "tools" / "release_tool").glob("*.py"))]:
        assert "store-keys" not in source.read_text(), source
    assert set(RC.PER_FREEZE) >= {"fast_tables", "fast_programs"}


def test_a_fast_table_of_another_commit_is_judged_per_program_by_its_key_fields(tmp_path):
    VT = RC.VT
    repo = tmp_path / "repo"
    commit = _git_repo(repo)
    c1 = commit({"src/core/a.mojo": "a\n", "tests/native/t.mojo": "t\n", "tools/ops/check_tiers.py": "1\n"})
    column = "sm_80_fast"
    rows = {("native", "t"): dict(kind="native", name="t", verdict="passed", key="k", ran_sha=c1, ran_date="d",
                                  job="nvc1-1", seconds="1", log="", detail="x")}

    def table():
        VT.write_table(repo / VT.LATEST, rows, VT.column_table(column), sha=c1, column=column, gpu="g", driver="d")
    fields = dict(schema="s", target="sm_80", mode="fast", form="front", names=["t"], args=["-O3"],
                  build_inputs={"x": "1"}, machine="x86_64", checks={"t": "p1"})
    c2 = commit({"src/core/a.mojo": "a2\n"})                                # a source no program key moved for
    table()
    assert "files a fast check reads moved" in VT.carry_fast_table(repo, c2, column, c1)       # the git rule alone
    assert VT.carry_fast_table(repo, c2, column, c1, programs=(fields, dict(fields))) == ""   # per program: carried
    table()
    moved = dict(fields, checks={"t": "p2"})
    assert VT.carry_fast_table(repo, c2, column, c1, programs=(fields, moved)).startswith(
        "1 program keys moved since %s (the program t)" % c1[:12])
    assert VT.fast_programs_moved(fields, dict(fields, args=["-O2"])) == ["the set's args"]
    assert VT.fast_programs_moved(fields, dict(fields, checks={"t": "p1", "u": "p3"})) == ["the program u"]
    assert VT.fast_programs_moved({}, fields) == ["no program keys of both commits"]
    c3 = commit({"tools/ops/check_tiers.py": "2\n"})                       # what runs the checks: no program key holds it
    assert "files a fast check reads moved" in VT.carry_fast_table(repo, c3, column, c1, programs=(fields, fields))


def test_a_carried_fast_table_hands_both_freezes_program_keys_to_the_carry_rule(tmp_path, monkeypatch):
    r = _release(tmp_path, monkeypatch)
    r.state["commit"] = COMMIT
    root = _fake_root(tmp_path, monkeypatch)
    kept = tmp_path / "kept"
    put(kept / RC.VT.column_table("sm_80_fast"), "table\n")
    then = {"checks": {"t": "p1"}}
    r.state["fast_programs"] = {"sm_80": {"checks": {"t": "p1"}}}
    seen = []
    monkeypatch.setattr(RC.VT, "carry_fast_table", lambda repo, sha, column, ran, programs=None: seen.append(
        (column, ran, programs)) or "")
    assert r.restore_fast("nvidia", dict(table=str(kept), commit="b" * 40, programs=then)) == ""
    assert seen == [("sm_80_fast", "b" * 40, (then, {"checks": {"t": "p1"}}))]
    assert r.state["fast_tables"]["nvidia"] == RC.sha256(root / RC.LATEST_DIR / RC.VT.column_table("sm_80_fast"))
    assert r.restore_fast("nvidia", dict(table=str(kept), commit="b" * 40)) == "" and seen[-1][2] is None


# ---- THE ONE CHECK (lane w506): a gate's fast rows kept per check; what a red job keeps; why a result is not reused

def _fast_run(dest, verdicts, commit=COMMIT, column="sm_80_fast"):
    """fast-checks/verdict-table/ of a fetched gate job (tools/ops/native_checks_gpu_job.sh): its table/, one row per
    check of VERDICTS {name: verdict}."""
    table = dest / "box-out" / "fast-checks" / "verdict-table" / "table"
    rows = {("native", n): dict(kind="native", name=n, verdict=v, key="K-" + n, ran_sha=commit, ran_date="2026-12-18",
                                job="j", seconds="1", log="", detail="") for n, v in verdicts.items()}
    RC.VT.write_table(table, rows, sha=commit, column=column, gpu="g", driver="d")
    return table.parent


def _red_fast_fetch(monkeypatch, verdicts, seen_env):
    """The fake box's fetch answering as a gate job whose fast part is red and whose other parts are green: the result
    line names the fast checks, the linked languages' rows are green, the fast part's table holds VERDICTS."""
    fake = RC.run

    def run(cmd, log, env=None, check=True, cwd=None):
        words = [str(c) for c in cmd]
        if "submit" in words:
            seen_env.append(env or {})
        rc = fake(cmd, log, env=env, check=check, cwd=cwd)
        if "fetch" in words:
            dest = Path(words[words.index("--dest") + 1])
            out = dest / "box-out"
            red = "result: red: the fast checks on this GPU: checks: 3 passed: 2 failed: 1"
            for name in ("gate-SUMMARY.md", "SUMMARY.md"):
                if (out / name).is_file():
                    text = (out / name).read_text()
                    (out / name).write_text(
                        text.replace("result: green", red).replace("verdict linked: not run: x", "verdict linked: green")
                        .replace("verdict fast: not run: x", "verdict fast: red: checks: 3 passed: 2 failed: 1"))
            (out / "install-linked" / "rc").mkdir(parents=True, exist_ok=True)
            for lang in RC.LINKED_LANGUAGES:
                (out / "install-linked" / "rc" / (lang + "-cuda")).write_text("0\n")
            (out / "install-linked" / "SUMMARY.md").write_text("# install checks\n\nresult: green\n")
            _fast_run(dest, verdicts)
        return rc
    monkeypatch.setattr(RC, "run", run)


def test_the_gate_env_words_and_what_the_gates_fast_part_may_start_from(tmp_path, monkeypatch):
    import re
    r = _gate_release(tmp_path, monkeypatch)
    env = r.gate_env("nvidia")
    plain = re.compile(r"^[A-Z_][A-Z0-9_]*=[A-Za-z0-9_.,:/@+=%-]*$")     # tools/nvidia_central.sh env_kv_ok
    assert all(plain.match(w) for w in env), env
    words = dict(w.split("=", 1) for w in env)
    assert words["CORE_COLUMNS"] == "cuda" and words["CAPI_INSTALL_LINKED"] == "1"
    # the gate machine's libraries: its own GPU's identical library FIRST (what the install must choose there), the
    # vendor's ONE verified library, the vendor's one fast library LAST; they do not grow with the targets
    assert words["CAPI_COLUMNS"] == ("mojolearn_core_sm_89_identical,mojolearn_core_sm_80_identical,"
                                     "mojolearn_core_sm_80_fast")
    assert words["CAPI_EXPECT_AUTO"] == "mojolearn_core_sm_89_identical"
    assert words["CAPI_FAST_CHECKS"] == COMMIT and words["CAPI_FAST_CARRY"] == "0"
    # the rows of a pre-freeze pass never count at a gate (they ran beside other bytes): the store-key carry is gone
    assert not hasattr(RC.Release, "fast_carry_ok") and not hasattr(RC.Release, "fast_pass_store_keys")
    # the gate's fast part starts from the staged rows only: its own empty table, no repository copy, no carry unasked
    gate_job = (RC.ROOT / "tools" / "ops" / "capi_gpu_gate_job.sh").read_text()
    assert 'NC_CARRY="${CAPI_FAST_CARRY:-0}" NC_TABLE_HOME="$RES.work/fast-tables" NC_FROM_REPO=0' in gate_job
    job = (RC.ROOT / "tools" / "ops" / "native_checks_gpu_job.sh").read_text()
    assert 'if [ "${NC_FROM_REPO:-1}" = 1 ]; then' in job
    assert job.index('if [ "${NC_FROM_REPO:-1}" = 1 ]; then') < job.index("--from-repo --column")
    central = (RC.ROOT / "tools" / "nvidia_central.sh").read_text()
    assert "fsrc=${NVC_FAST_SEED:-$NVC_HOME/tables/sm_80_fast}" in central
    assert central.index('*" CAPI_FAST_CARRY=0 "*)') < central.index('*" CAPI_FAST_CHECKS="*)')


def test_one_red_fast_check_keeps_the_rest_and_the_next_gate_is_offered_them_per_check(tmp_path, monkeypatch):
    """The 0.9.1 case: the gate passes everything but one fast check. The job is red, and it keeps: the columns, the
    smoke, the linked rows, and the fast rows per check. At the next freeze over the same library bytes no column, no
    smoke and no linked language runs, and the fast part starts from the kept rows (CAPI_FAST_CARRY=1): the job then
    carries each row that passed at its own key and runs the rest."""
    r = _gate_release(tmp_path, monkeypatch)
    box = _fake_box(r, monkeypatch)
    seen_env = []
    _red_fast_fetch(monkeypatch, {"a_check": "passed", "b_check": "passed", "gbdt_check": "failed"}, seen_env)
    monkeypatch.setattr(RC.Release, "fast_owed", lambda self, vendor: ["device sm_80_fast: no table"])
    monkeypatch.setattr(RC.Release, "linked_owed", lambda self, vendor: ["install go-cuda: no verdict"])
    written = []
    monkeypatch.setattr(RC.Release, "write_linked", lambda self, vendor, job, dest: written.append((vendor, job)))
    # the first gate of the version: nothing kept yet, every fast check runs
    with pytest.raises(RC.Owed, match="every fast check runs: no green fastrows:nvidia in a freeze of"):
        r.gate("nvidia")
    envs, _script = box["submitted"][-1]
    assert envs["CAPI_FAST_CARRY"] == "0" and envs["CAPI_FAST_CHECKS"] == COMMIT and "NVC_FAST_SEED" not in seen_env[-1]
    key = r.state["steps"]["gate-nvidia"]["keys"]["fastrows:nvidia"]
    assert key and key == RC.FR.rows_key(r, "nvidia")
    # the job is red for one fast check: a test failure, and what it keeps is said
    with pytest.raises(RC.Failed, match="KEPT from this job") as e:
        r.gate("nvidia")
    said = str(e.value)
    assert e.value.kind == "test" and "the fast checks on this GPU" in said
    assert "cuda column" in said and "the installed smoke" in said
    assert "the linked rows are written" in said and "2 of 3 fast rows passed and are kept" in said
    assert written == [("nvidia", "tag-nvc1-1")]
    carry = r.state["carry"]
    assert set(carry) == {"column:cuda", "smoke:nvidia", "linked:nvidia", "fastrows:nvidia"}
    entry = carry["fastrows:nvidia"]
    assert (entry["passed"], entry["rows"], entry["commit"], entry["key"]) == (2, 3, COMMIT, key)
    assert "L40S" in entry["gpu"] and (Path(entry["table"]) / "table" / "verdicts.tsv").is_file()
    assert entry["table_sha256"] == r.kept_sha(entry["table"])
    # the fix touches one check program: a new freeze, the same library bytes
    r.refreeze()
    r.state["commit"] = "d" * 40
    _freeze_files(r)
    monkeypatch.setattr(RC.Release, "linked_owed", lambda self, vendor: [])
    with pytest.raises(RC.Owed, match="the 2 rows that passed at the freeze cccccccccccc") as e:
        r.gate("nvidia")
    assert "runs: fast;" in str(e.value) and "carried: cuda carried from the freeze" in str(e.value)
    envs, script = box["submitted"][-1]
    assert script == RC.GATE_JOB and "CORE_COLUMNS" not in envs and "CAPI_INSTALL_LINKED" not in envs
    assert envs["CAPI_SMOKE"] == "carried" and envs["CAPI_FAST_CARRY"] == "1" and envs["CAPI_FAST_CHECKS"] == "d" * 40
    assert seen_env[-1]["NVC_FAST_SEED"] == entry["table"]      # the submit tool stages exactly the kept directory
    parts = r.state["steps"]["gate-nvidia"]["parts"]
    assert parts["fast_carry"] is True and parts["fast_seed"]["table_sha256"] == entry["table_sha256"]
    assert parts["fast_seed"]["commit"] == COMMIT
    # what this freeze was offered is re-hashed at admit and publish like every carried part
    r.state.setdefault("carried", {})["fastrows:nvidia"] = dict(parts["fast_seed"])
    assert r.carried_problems() == []
    (Path(entry["table"]) / "table" / "verdicts.tsv").write_text("edited\n")
    assert any("fastrows:nvidia: the kept table" in p for p in r.carried_problems())


def test_the_kept_fast_rows_are_offered_only_over_the_same_bytes_gpu_and_version(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    _fake_box(r, monkeypatch)
    key = RC.FR.rows_key(r, "nvidia")
    assert RC.FR.keep(r, "nvidia", tmp_path / "nothing", key, "tag-1", "NVIDIA L40S, 550.54") == ""   # no table: none
    made = tmp_path / "job"
    _fast_run(made, {"a_check": "passed", "b_check": "failed"})
    line = RC.FR.keep(r, "nvidia", made, key, "tag-1", "NVIDIA L40S, 550.54")
    assert line.startswith("1 of 2 fast rows passed and are kept for the next gate of %s" % VERSION)
    seed, why = RC.FR.seed(r, "nvidia", "gate-nvidia")
    assert seed == Path(r.state["carry"]["fastrows:nvidia"]["table"]) and "the 1 rows that passed" in why
    # a rerun of this very freeze keeps its rows in its own directory; another freeze's are never overwritten
    r.state["commit"] = "d" * 40
    _freeze_files(r)
    first = r.state["carry"]["fastrows:nvidia"]["table"]
    RC.FR.keep(r, "nvidia", made, key, "tag-2", "NVIDIA L40S, 550.54")
    assert r.state["carry"]["fastrows:nvidia"]["table"] != first and Path(first).is_dir()
    # another fast library, CPU library or runner: the key differs, nothing is offered, and the reason names the file
    _freeze_files(r, fast80=b"fast-80-other")
    seed, why = RC.FR.seed(r, "nvidia", "gate-nvidia")
    assert seed is None and why.startswith("every fast check runs: its inputs changed since the green run at dddddddddddd: "
                                           "1 libraries whose content changed (libmojolearn_core_sm_80_fast.so)")
    _freeze_files(r, shared=b"math-other")
    assert "libMojolearnMath.so" in RC.FR.seed(r, "nvidia", "gate-nvidia")[1]
    _freeze_files(r)
    assert RC.FR.seed(r, "nvidia", "gate-nvidia")[0] is not None
    # another GPU model, another version, an edited kept table, --redo of the gate, --record-all: nothing is offered
    entry = r.state["carry"]["fastrows:nvidia"]
    entry["gpu"] = "NVIDIA A100, 550.54"
    assert "ran on NVIDIA A100" in RC.FR.seed(r, "nvidia", "gate-nvidia")[1]
    entry["gpu"] = "NVIDIA L40S, 550.54"
    entry["version"] = "0.9.1"
    assert "is of 0.9.1, not %s" % VERSION in RC.FR.seed(r, "nvidia", "gate-nvidia")[1]
    entry["version"] = VERSION
    r.args.redo = "gate-nvidia"
    assert RC.FR.seed(r, "nvidia", "gate-nvidia") == (None, "every fast check runs: --redo gate-nvidia")
    r.args.redo = ""
    r.args.record_all = True
    assert RC.FR.seed(r, "nvidia", "gate-nvidia")[1] == "every fast check runs: --record-all"
    r.args.record_all = False
    (Path(entry["table"]) / "table" / "verdicts.tsv").write_text("edited\n")
    assert "the kept evidence of fastrows:nvidia is gone or changed" in RC.FR.seed(r, "nvidia", "gate-nvidia")[1]


def test_the_amd_gate_stages_the_kept_rows_on_the_droplet_or_carries_none(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    box = _fake_box(r, monkeypatch)
    monkeypatch.setattr(RC.Release, "fast_owed", lambda self, vendor: ["device gfx942_fast: no table"])
    made = tmp_path / "job"
    _fast_run(made, {"a_check": "passed"}, column="gfx942_fast")
    RC.FR.keep(r, "amd", made, RC.FR.rows_key(r, "amd"), "tag-amd-0", "AMD Instinct MI300X OAM driver 6.8")
    staged = []
    monkeypatch.setattr(RC.Release, "stage_amd_fast_seed",
                        lambda self, logs, src: staged.append(Path(src)) or "NC_FAST_TABLE_SEED=/root/seed/table")
    with pytest.raises(RC.Owed, match="the 1 rows that passed"):
        r.gate("amd")
    envs, _script = box["submitted"][-1]
    assert envs["CAPI_FAST_CARRY"] == "1" and envs["NC_FAST_TABLE_SEED"] == "/root/seed/table"
    assert staged == [Path(r.state["carry"]["fastrows:amd"]["table"])]
    # the staging fails: no row is carried and it is said
    r.state["steps"].pop("gate-amd")
    monkeypatch.setattr(RC.Release, "stage_amd_fast_seed", lambda self, logs, src: "")
    with pytest.raises(RC.Owed, match="the kept rows could not be staged on the droplet"):
        r.gate("amd")
    envs, _script = box["submitted"][-1]
    assert envs["CAPI_FAST_CARRY"] == "0" and "NC_FAST_TABLE_SEED" not in envs
    assert "fast_seed" not in r.state["steps"]["gate-amd"]["parts"]


def test_the_reason_a_column_is_not_carried_names_what_moved(tmp_path, monkeypatch):
    r = _gate_release(tmp_path, monkeypatch)
    _fake_box(r, monkeypatch)
    with pytest.raises(RC.Owed, match="submitted"):
        r.gate("nvidia")
    assert r.gate("nvidia").startswith("green")
    assert set(r.state["carry"]["column:cuda"]["inputs"]) == {"libraries", "runner_files", "harness", "manifests",
                                                             "version"}
    r.refreeze()
    r.state["commit"] = "d" * 40
    _freeze_files(r, unit80=b"unit-80-other")
    _entry, why = r.carried("column:cuda", r.column_key("cuda"), "gate-nvidia")
    assert why == ("its inputs changed since the green run at cccccccccccc: 1 libraries whose content changed "
                   "(libmojolearn_unit_trees_sm_80_identical.so)")
    # a unit of another NVIDIA library than the verified one moves nothing of the column: it is carried
    _freeze_files(r, unit89=b"unit-89-other")
    assert r.carried("column:cuda", r.column_key("cuda"), "gate-nvidia")[0] is not None
    assert RC.inputs_changed(None, {}) == "" and RC.inputs_changed({"harness": "a"}, {"harness": "b"}) == \
        ": the verify harness"
    assert RC.kind_of_gate("red: the downloads: x") == "infrastructure" and RC.kind_of_gate("") == "infrastructure"
    assert RC.kind_of_gate("red: the installed smoke: python3 has no venv module") == "dependency"
    assert RC.kind_of_gate("red: the installed smoke: DIFFERS") == "product"
    assert RC.kind_of_gate("red: cuda rc 1") == "product"


def test_the_apple_column_runs_once_over_the_shipped_bytes_with_their_keys_and_this_macs_priors(tmp_path, monkeypatch):
    """ONE APPLE VERIFICATION per freeze (lane w506): smoke-macos's column over the unpacked wheel, the pack's shipped
    keys placed beside the libraries, units taken from this Mac's prior records by the one decision; --record-all takes
    none. (The Apple build tool verifies nothing in a release: APPLE_RELEASE_CHECK=0.)"""
    import column_records
    r = _release(tmp_path, monkeypatch)
    r.state["commit"] = COMMIT
    (r.dist("macos") / "unit-keys").mkdir(parents=True)
    out = r.rel / "smoke-macos"
    lib = tmp_path / "libs" / ("lib%s.dylib" % CC.library("metal"))
    cmds = []

    def run(cmd, log, env=None, check=True, cwd=None):
        words = [str(c) for c in cmd]
        cmds.append(words)
        if "unpack" in words:
            put(Path(words[words.index("--out") + 1]) / lib.name, "metal")
            if with_host[0]:
                put(Path(words[words.index("--out") + 1]) / "libmojolearn_core.dylib", "host")
        elif "tools/mac_slot.py" in words:
            put(Path(words[-1]) / "core-verify.json", evidence("metal"))
        return 0
    monkeypatch.setattr(RC, "run", run)
    monkeypatch.setattr(RC.Release, "library_sha", lambda self, library: None)
    monkeypatch.setattr(RC.CHANGED, "store", lambda column, name: None)
    monkeypatch.setattr(column_records, "priors", lambda column: ["/records/a.json.gz", "/records/b"])
    # the CPU library must be beside the Metal one before the column starts (its device='cpu' lanes load it from
    # there): without it the step stops by name and no verify is started
    with_host = [False]
    with pytest.raises(RC.Failed, match="holds no libmojolearn_core.dylib"):
        r.metal_column(out, lib, "k" * 64)
    assert not any("tools/mac_slot.py" in c for c in cmds)
    with_host[0] = True
    del cmds[:]
    r.metal_column(out, lib, "k" * 64)
    unpack, column = cmds[0], cmds[1]
    assert unpack[unpack.index("--keys-from") + 1] == str(r.dist("macos") / "unit-keys")
    at = column.index("--lib-dir")
    assert column[at + 1] == str(out / "shipped-lib")
    assert column[at + 2:] == ["--reuse-unchanged", "/records/a.json.gz", "--reuse-unchanged", "/records/b",
                               str(out / "core-verify-metal")]
    assert r.state["carry"]["column:metal"]["key"] == "k" * 64
    # --record-all: no prior is given, every unit runs
    r.args.record_all = True
    del cmds[:]
    r.metal_column(out, lib, "k" * 64)
    assert "--reuse-unchanged" not in cmds[1]
    # the Apple build tool's own check stays out of a release (one Metal verify per freeze)
    import inspect
    assert "APPLE_RELEASE_CHECK" in inspect.getsource(RC.Release.apple_libs)
