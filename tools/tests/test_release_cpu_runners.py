# SPDX-License-Identifier: Apache-2.0
"""Tool tests for tools/release_tool/cpu_runners.py, the release step cpu-runners (lane w525; AGENTS.md "Two CPU
architectures at the release"): the Arm CPU column on a free GitHub runner, through .github/workflows/cpu-column.yml.
Nothing runs: gh is replaced by a function that records each call and writes what GitHub would answer, and the run's
artifact is written by hand as the workflow leaves it."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import release_capi as RC  # noqa: E402
import release_rehearsal as RR  # noqa: E402

VERSION, COMMIT = "0.9.2", "e" * 40
ARM = "cpu-arm64-macos"
WHEEL = "mojolearn-0.9.2-py3-none-macosx_15_0_arm64.whl"
LIB_SHA = "1" * 64
KEY = "k" * 64
LANES = ("estimator:KMeans", "function:wilcoxon", "layer:ssd_scan")


@pytest.fixture(autouse=True)
def _no_tree(monkeypatch):
    monkeypatch.setattr(RC.Release, "ensure_tree", lambda self: None)
    monkeypatch.setattr(RC.STATUS, "note_timing", lambda *a, **k: None)


def _release(tmp_path, monkeypatch, **args):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    base = dict(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="", retry="", plan=False,
                refreeze=False, record_all=False, crates=False, fast_pass=False)
    base.update(args)
    r = RC.Release(argparse.Namespace(**base))
    r.state["commit"] = COMMIT
    wheel = r.dist("macos") / WHEEL
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(b"the sealed macOS package")
    r.state["gate_assets"] = {str(wheel.relative_to(r.rel)): RC.sha256(wheel)}
    r.state["steps"]["candidate"] = dict(status="done", line="fixture")
    r.column_key = lambda column: KEY
    r.library_files = lambda platform: {"libmojolearn_core.dylib": LIB_SHA} if platform == "macos" else {}
    return r, wheel


def _doc(outcomes=None, exit_code=0):
    outcomes = outcomes or {"layer:ssd_scan": "NOT_ON_COLUMN"}
    cells = [dict(kind=1, lane=lane, outcome=outcomes.get(lane, "MATCHED"), digest="%064x" % i,
                  expected="f" * 64 if outcomes.get(lane) == "DIFFERS" else "%064x" % i, ns=10)
             for i, lane in enumerate(LANES)]
    counts = {"matched": sum(c["outcome"] == "MATCHED" for c in cells),
              "not_on_column": sum(c["outcome"] == "NOT_ON_COLUMN" for c in cells)}
    # (audit w525a) the column tool's merged document says the machine it ran on (core_verify_merge.py)
    return {"format": "mojolearn.core-verify-evidence.v1", "cells": cells, "counts": counts, "exit": exit_code,
            "verdict": "VERIFIED" if exit_code == 0 else "MISMATCH",
            "provenance": dict(version=VERSION, numeric_mode="identical", device_code=1, vendor="cpu"),
            "machine": {"system": "Darwin", "arch": "arm64"}}


def _machine(r, wheel, token, **more):
    return dict(dict(column=ARM, system="Darwin", arch="arm64", cpu_name="Apple M1 (Virtual)", cores="3",
                     mem_kb=str(7 * 1048576), runner_label="macos-15", imageos="macos15", imageversion="20261215",
                     ref=COMMIT, release=VERSION, tag=r.gate_tag, wheel_name=WHEEL, token=token,
                     wheel_sha256=RC.sha256(wheel), lib_file="libmojolearn_core.dylib", lib_sha=LIB_SHA, workers="1",
                     busy="mean 2.8, max 3.0", rc="0"), **more)


def _owed(r, token):
    """The step's record after its dispatch with TOKEN, and the run's whole run-name."""
    r.state["steps"]["cpu-runners"] = dict(status="owed", line="x", tokens={ARM: token})
    return "cpu-column %s %s %s %s" % (ARM, VERSION, COMMIT, token)


def _gh(monkeypatch, listed, artifact):
    """gh replaced: every call recorded; `run list` answers LISTED[-1]; `run download` writes ARTIFACT[-1]."""
    calls = []

    def run(cmd, log, env=None, check=True, cwd=None):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(listed[-1]) if cmd[:3] == ["gh", "run", "list"] else "")
        if cmd[:3] == ["gh", "run", "download"]:
            folder = Path(cmd[cmd.index("-D") + 1])
            machine, doc = artifact[-1]
            (folder / "column").mkdir(parents=True)
            (folder / "machine.json").write_text(json.dumps(machine))
            (folder / "column" / "core-verify.json").write_text(json.dumps(doc))
            (folder / "column" / "column.record.json.gz").write_bytes(b"\x1f\x8b record")
        return 0
    monkeypatch.setattr(RC, "run", run)
    return calls


def test_the_arm_column_is_dispatched_once_with_the_sealed_package_and_read_by_its_token(tmp_path, monkeypatch):
    r, wheel = _release(tmp_path, monkeypatch)
    listed, artifact = [[]], []
    calls = _gh(monkeypatch, listed, artifact)
    with pytest.raises(RC.Owed, match="cpu-column.yml dispatched on %s" % re.escape(r.freeze_branch)):
        r.step_cpu_runners()
    dispatch = calls[-1]
    token = r.state["steps"]["cpu-runners"]["tokens"][ARM]
    assert dispatch[:4] == ["gh", "workflow", "run", RC.CPU_COLUMN_WORKFLOW] and re.fullmatch("[0-9a-f]{16}", token)
    assert dispatch[dispatch.index("--ref") + 1] == r.freeze_branch
    given = dict(dispatch[i + 1].split("=", 1) for i, a in enumerate(dispatch) if a == "-f")
    assert given == dict(column=ARM, runner="macos-15", ref=COMMIT, release=VERSION, tag=r.gate_tag,
                         wheel_name=WHEEL, wheel_sha256=RC.sha256(wheel), token=token)
    assert set(given) == set(RC.CPU_COLUMN_INPUTS) and "tokens" in RC.KEPT
    title = "cpu-column %s %s %s %s" % (ARM, VERSION, COMMIT, token)
    for runs, raises, match in (
            ([], RC.Owed, "is not listed yet"),
            ([dict(databaseId=90, displayTitle=title, status="in_progress")], RC.Owed, "run 90 is in_progress"),
            # (audit w525a) a run that only shares the token as a word, or names another commit, is not this run
            ([dict(databaseId=89, displayTitle="cpu-column %s %s %s %s" % (ARM, VERSION, "f" * 40, token),
                   status="completed", conclusion="success"),
              dict(databaseId=88, displayTitle="other " + token, status="completed", conclusion="success")],
             RC.Owed, "is not listed yet"),
            ([dict(databaseId=90, displayTitle=title, status="completed", conclusion="success")] * 2, RC.Failed,
             "2 cpu-column.yml runs are named")):
        listed.append(runs)
        with pytest.raises(raises, match=match):
            r.step_cpu_runners()
    assert sum(c[:3] == ["gh", "workflow", "run"] for c in calls) == 1   # dispatched once
    listed.append([dict(databaseId=91, displayTitle=title, status="completed", conclusion="success")])
    artifact.append((_machine(r, wheel, token), _doc()))
    line = r.step_cpu_runners()
    assert line.startswith("%s column verified on Darwin arm64 (Apple M1 (Virtual), 3 cores, 7 GiB" % ARM)
    assert "3 verify tests, 2 matched the recorded references, 1 not on this column (GPU-only)" in line
    assert "busy cores mean 2.8, max 3.0 of 3" in line
    # kept for admit and the record, and in THE CARRY under its key
    assert json.loads((r.rel / "reports" / ("%s.json" % ARM)).read_text())["exit"] == 0
    assert (r.rel / "records" / ("%s.record.json.gz" % ARM)).is_file()
    assert r.state["carry"]["column:" + ARM]["key"] == KEY and r.state["carry"]["column:" + ARM]["tag"] == "gh-91"


def test_an_unchanged_macos_cpu_library_is_carried_and_nothing_is_dispatched(tmp_path, monkeypatch):
    r, wheel = _release(tmp_path, monkeypatch)
    listed, artifact = [[]], []
    calls = _gh(monkeypatch, listed, artifact)
    report = tmp_path / "kept.json"
    report.write_text(json.dumps(_doc()))
    r.carry_put("column:" + ARM, KEY, report=report, tag="gh-80")
    r.state["steps"].pop("cpu-runners", None)
    line = r.step_cpu_runners()
    assert "carried from the freeze at" in line and calls == []
    assert r.state["carried"][ARM]["key"] == KEY and (r.rel / "reports" / ("%s.json" % ARM)).is_file()
    # --redo takes nothing from THE CARRY: it dispatches
    r.args.redo = "cpu-runners"
    with pytest.raises(RC.Owed, match="dispatched"):
        r.step_cpu_runners()


def test_a_test_that_differs_on_arm_fails_naming_it_and_is_never_kept(tmp_path, monkeypatch):
    r, wheel = _release(tmp_path, monkeypatch)
    title = _owed(r, "a" * 16)
    listed = [[dict(databaseId=92, displayTitle=title, status="completed", conclusion="failure")]]
    artifact = [(_machine(r, wheel, "a" * 16, rc="1"), _doc({"estimator:KMeans": "DIFFERS"}, exit_code=1))]
    _gh(monkeypatch, listed, artifact)
    # named with both digests (the first 16 hex: the run's own digest, then the recorded reference)
    with pytest.raises(RC.Failed, match=r"1 of 3 verify tests did not match the recorded references: "
                                        r"estimator:KMeans \(DIFFERS, digest 0{16}, reference f{16}\)") as e:
        r.step_cpu_runners()
    assert e.value.kind == "product"
    assert not (r.rel / "reports" / ("%s.json" % ARM)).exists() and "column:" + ARM not in (r.state.get("carry") or {})


@pytest.mark.parametrize("conclusion", ["cancelled", "timed_out", "startup_failure", "skipped", None])
def test_a_cancelled_or_timed_out_run_is_a_failure_never_green(tmp_path, monkeypatch, conclusion):
    # (audit w525a) nothing of its artifact is read, even a green-looking one
    r, wheel = _release(tmp_path, monkeypatch)
    title = _owed(r, "c" * 16)
    listed = [[dict(databaseId=94, displayTitle=title, status="completed", conclusion=conclusion)]]
    calls = _gh(monkeypatch, listed, [(_machine(r, wheel, "c" * 16), _doc())])
    with pytest.raises(RC.Failed, match="ended %s, not success" % conclusion) as e:
        r.step_cpu_runners()
    assert e.value.kind == "infrastructure" and "--retry cpu-runners" in str(e.value)
    assert not any(c[:3] == ["gh", "run", "download"] for c in calls)
    assert not (r.rel / "reports" / ("%s.json" % ARM)).exists()


@pytest.mark.parametrize("wrong, words", [
    (dict(arch="x86_64"), "arch 'x86_64', not 'arm64'"),
    (dict(system="Linux"), "system 'Linux', not 'Darwin'"),
    (dict(wheel_sha256="0" * 64), "wheel_sha256"),
    (dict(wheel_name="mojolearn-0.9.2-py3-none-macosx_14_0_arm64.whl"), "wheel_name"),
    (dict(ref="f" * 40), "ref"),
    (dict(release="0.9.1"), "release '0.9.1', not '0.9.2'"),
    (dict(tag="gate-inputs-0.9.2-000000000000"), "tag"),
    (dict(token="d" * 16), "token"),
    (dict(lib_sha="2" * 64),
     "the installed libmojolearn_core.dylib is 222222222222, the sealed package's 111111111111"),
])
def test_a_run_that_is_not_this_column_of_this_package_is_refused(tmp_path, monkeypatch, wrong, words):
    r, wheel = _release(tmp_path, monkeypatch)
    title = _owed(r, "b" * 16)
    listed = [[dict(databaseId=93, displayTitle=title, status="completed", conclusion="success")]]
    _gh(monkeypatch, listed, [(_machine(r, wheel, **dict(dict(token="b" * 16), **wrong)), _doc())])
    with pytest.raises(RC.Failed, match=re.escape(words)):
        r.step_cpu_runners()
    assert not (r.rel / "reports" / ("%s.json" % ARM)).exists()


@pytest.mark.parametrize("change, words", [
    (dict(machine={"system": "Linux", "arch": "x86_64"}), "ran on Linux x86_64, not the cpu-arm64-macos column's"),
    (dict(machine=None), "says no machine"),
    (dict(provenance=dict(version=VERSION, numeric_mode="identical", device_code=3, vendor="metal")),
     "device_code 3, not the host library's 1"),
    (dict(provenance=dict(version=VERSION, numeric_mode="fast", device_code=1, vendor="cpu")), "a 'fast' library"),
    (dict(provenance=dict(version="0.9.1", numeric_mode="identical", device_code=1, vendor="cpu")),
     "version 0.9.1, not 0.9.2"),
])
def test_an_evidence_document_that_is_not_the_arm_columns_is_refused(tmp_path, monkeypatch, change, words):
    # (audit w525a) the document itself: the host library, identical, this version, on the column's machine
    r, wheel = _release(tmp_path, monkeypatch)
    title = _owed(r, "e" * 16)
    doc = {k: v for k, v in dict(_doc(), **change).items() if v is not None}
    listed = [[dict(databaseId=95, displayTitle=title, status="completed", conclusion="success")]]
    _gh(monkeypatch, listed, [(_machine(r, wheel, "e" * 16), doc)])
    with pytest.raises(RC.Failed, match=re.escape(words)):
        r.step_cpu_runners()
    assert not (r.rel / "reports" / ("%s.json" % ARM)).exists()


def test_the_package_must_be_the_sealed_one_and_the_runner_is_its_tag_floor(tmp_path, monkeypatch):
    r, wheel = _release(tmp_path, monkeypatch)
    _gh(monkeypatch, [[]], [])
    with pytest.raises(RC.Owed, match="not sealed yet"):
        r.state["steps"].pop("candidate")
        r.step_cpu_runners()
    r.state["steps"]["candidate"] = dict(status="done", line="fixture")
    wheel.write_bytes(b"other bytes")
    with pytest.raises(RC.Failed, match="is not the bytes sealed on"):
        r.step_cpu_runners()
    # 0.9.1's wheel is tagged macosx_26_0: the free standard macos-26 runs it
    assert RC.Release.runner_label("macos", Path("mojolearn-0.9.1-py3-none-macosx_26_0_arm64.whl")) == "macos-26"
    # a floor older than every hosted macOS runs on the oldest one
    assert RC.Release.runner_label("macos", Path("mojolearn-0.9.1-py3-none-macosx_14_0_arm64.whl")) == "macos-15"
    # (audit w525a) only GitHub's free standard macOS labels, which are the hosted labels the channels know
    import release_channels as CH
    assert RC.CPU_COLUMN_RUNNERS == tuple(CH.MACOS_RUNNERS.values())
    monkeypatch.setattr(CH, "macos_runners", lambda names: (["macos-15-xlarge"], []))
    with pytest.raises(RC.Failed, match="not one of GitHub's free standard macOS labels"):
        RC.Release.runner_label("macos", Path(WHEEL))
    monkeypatch.undo()
    assert RC.Release.runner_label("macos", Path(WHEEL)) == "macos-15"
    with pytest.raises(RC.Failed, match="Intel macOS wheel"):
        RC.Release.runner_label("macos", Path("mojolearn-0.9.2-py3-none-macosx_15_0_x86_64.whl"))
    with pytest.raises(RC.Failed, match="no runner rule for a linux CPU column"):
        RC.Release.runner_label("linux", Path("mojolearn_core-0.9.2-py3-none-manylinux_2_35_aarch64.whl"))


def test_the_step_and_its_workflow_are_one_mechanism_for_every_github_column():
    """The column is the release's: admitted with the others, its evidence from cpu-runners, the workflow declares
    exactly what the step passes (the rehearsal's table), the column tool is the one every column runs, and the run
    records no references and allows no owed lane."""
    assert RC.COLUMNS[ARM] == ("cpu-runners", "mojolearn_core") and RC.CW.RT.runner_columns() == (ARM,)
    S = RC.STEPS.index
    assert S("candidate") < S("cpu-runners") < S("admit") < S("publish")
    assert "cpu-runners" in RC.Freeze.RETOOL_REASKS
    text = (ROOT / ".github" / "workflows" / RC.CPU_COLUMN_WORKFLOW).read_text()
    assert set(RR.dispatch_inputs(text)) == set(RC.CPU_COLUMN_INPUTS)
    assert RR.workflow_inputs()[RC.CPU_COLUMN_WORKFLOW] == set(RC.CPU_COLUMN_INPUTS)
    assert "bash tools/ops/core_verify_column.sh --target host" in text
    assert "--allow-owed" not in text.split("NO --allow-owed")[-1] and "gen_verify_table" not in text
    assert "inputs.token" in text and "workflow_dispatch:" in text and "\n  push:" not in text
    # (audit w525a) THE WORKFLOW'S OWN RULES, read from its text (it is never run here)
    # least privilege: read only, no write anywhere
    assert "\npermissions:\n  contents: read\n" in text and ": write" not in text
    # every action pinned by its full commit, as the repository's other workflows pin them
    uses = re.findall(r"uses:\s*(\S+)", text)
    assert uses and all(re.fullmatch(r"actions/[a-z-]+@[0-9a-f]{40}", u) for u in uses), uses
    # the free standard macOS labels only, refused by a Linux guard job BEFORE a macOS job is asked for
    # (every workflow's labels against the one list: test_release_channels.py)
    assert "runs-on: ubuntu-24.04" in text and "%s) ;;" % "|".join(RC.CPU_COLUMN_RUNNERS) in text
    assert "runs-on: ${{ needs.guard.outputs.runner }}" in text and "needs: guard" in text
    # no runner context in a job's env (GitHub does not give it there)
    job_env = re.findall(r"\n    env:\n((?:      .*\n)+)", text)
    assert job_env and not any("runner." in block for block in job_env)
    # the wheel only by its digest, hashed again; a timeout; the plan from the runner's own memory; the installed
    # package's models handed over; every test that did not match named with both digests; the contents listed
    assert 'select(.digest == \\"sha256:$WHEEL_SHA256\\")' in text and "releases/assets/$id" in text
    assert "shasum -a 256" in text and re.search(r"timeout-minutes: \d+", text.split("  column:")[1])
    assert "sysctl -n hw.memsize" in text and "MOJOLEARN_COLUMN_MEM_KB" in text and "--workers" not in text
    assert '--models-dir "$PKG/models"' in text and 'no models directory' in text
    assert 'digest %s reference %s' in text and "failed.txt" in text and "sys.exit(1 if bad" in text
    assert "busy cores: $busy of $cores" in text and "CONTENTS.txt" in text
    assert "if-no-files-found: error" in text


def test_the_plan_shows_the_arm_column_running_then_carried(tmp_path, monkeypatch):
    """`--plan` (evidence.carry_plan) names the Arm CPU column: RUNS on its GitHub runner until a green run of this
    version holds its key, then CARRIED; status MACHINE names where it runs."""
    r, wheel = _release(tmp_path, monkeypatch)
    lines = [ln for ln in r.carry_plan() if ln.strip().startswith("%s column" % ARM)]
    assert len(lines) == 1 and "RUNS:" in lines[0] and RC.CPU_COLUMN_WORKFLOW in lines[0] and WHEEL in lines[0]
    report = tmp_path / "kept.json"
    report.write_text(json.dumps(_doc()))
    r.carry_put("column:" + ARM, KEY, report=report, tag="gh-80")
    lines = [ln for ln in r.carry_plan() if ln.strip().startswith("%s column" % ARM)]
    assert len(lines) == 1 and "CARRIED:" in lines[0]
    assert "GitHub" in RC.STATUS.MACHINE["cpu-runners"]
    # (audit w525a) it starts right after candidate seals the macOS package and overlaps the gates, the toolbox and the
    # Apple column; only admit and publish come after it
    assert ("cpu-runners", "gate-nvidia", "gate-amd", "toolbox", "smoke-macos") in RC.STATUS.OVERLAP
    S = RC.STEPS.index
    assert S("cpu-runners") == S("candidate") + 1 and S("cpu-runners") < S("toolbox") < S("smoke-macos") < S("admit")


def test_after_a_retool_the_workflow_runs_from_a_branch_at_the_checks_commit(tmp_path, monkeypatch):
    """The column's key hashes the checks tree's workflow (carry.column_key): after a --retool the workflow is
    dispatched on release/<version>-checks-<sha10> pushed at the checks commit, and the run list is read there."""
    r, wheel = _release(tmp_path, monkeypatch)
    pushed = []
    monkeypatch.setattr(RC, "git", lambda *a, check=True: pushed.append(a) or "")
    assert r.runner_branch() == r.freeze_branch and r.runner_ref() == r.freeze_branch and pushed == []
    r.state["checks_commit"] = "f" * 40
    assert r.runner_branch() == "release/%s-checks-%s" % (VERSION, "f" * 10)
    assert r.runner_ref() == r.runner_branch()
    assert pushed == [("push", "-q", "origin", "%s:refs/heads/release/%s-checks-%s" % ("f" * 40, VERSION, "f" * 10))]
