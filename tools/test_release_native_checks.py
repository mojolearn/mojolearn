"""Tooling test for tools/release_native_checks.py and its two release steps (native-checks, native-checks-gpu): the
dispatch, the reuse of a run of the same commit, the wait, the SUMMARY.md download and parse, the release's refusal
and the measurement build's report. Recorded fixtures in tools/test_release_native_checks_fixtures/ (SUMMARY files
written by tools/ops/native_checks_report.py summarize, `gh run list/view --json` rows of the fields the module
asks for, a submit log in the box_persist.py format). No network: gh is a fake."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release_native_checks as nc  # noqa: E402

FIX = ROOT / "tools" / "test_release_native_checks_fixtures"
C = "a" * 40


def fixture(name):
    return (FIX / name).read_text()


class FakeGh:
    """`gh` answering from the fixtures: list -> run_list.json (plus whatever a dispatch added), view -> the views
    in order (the last repeats), download -> writes the named SUMMARY fixture."""

    def __init__(self, rows=None, views=("run_view_done.json",), summary="SUMMARY_fail.md", dispatched_id=6000):
        self.rows = json.loads(fixture("run_list.json")) if rows is None else rows
        self.views = list(views)
        self.summary = summary
        self.dispatched_id = dispatched_id
        self.calls = []

    def __call__(self, args):
        self.calls.append(list(args))
        if args[:2] == ["workflow", "run"]:
            self.rows.insert(0, {"databaseId": self.dispatched_id, "displayTitle": nc.title(C),
                                 "status": "queued", "conclusion": "", "createdAt": "2026-12-04T12:00:00Z",
                                 "url": f"https://github.com/o/r/actions/runs/{self.dispatched_id}"})
            return 0, "", ""
        if args[:2] == ["run", "list"]:
            return 0, json.dumps(self.rows), ""
        if args[:2] == ["run", "view"]:
            name = self.views.pop(0) if len(self.views) > 1 else self.views[0]
            return 0, fixture(name), ""
        if args[:2] == ["run", "download"]:
            if self.summary:
                out = Path(args[args.index("-D") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "SUMMARY.md").write_text(fixture(self.summary))
                return 0, "", ""
            return 1, "", "no artifact matches any of the names or patterns provided"
        raise AssertionError(args)

    def dispatched(self):
        return [c for c in self.calls if c[:2] == ["workflow", "run"]]


def quiet(*_a, **_k):
    return None


def test_parse_summary_failing_names_and_counts():
    got = nc.parse_summary(fixture("SUMMARY_fail.md"))
    assert got == dict(total=5, passed=2, failed=2, missing=1,
                       failing=["spectral_embed", "umap_layout", "trees_predict"])
    assert not nc.ok(got)
    assert nc.verdict_line(got) == ("native checks 2/5; 2 failed, 1 missing: spectral_embed, umap_layout, "
                                    "trees_predict")
    passed = nc.parse_summary(fixture("SUMMARY_pass.md"))
    assert nc.ok(passed) and nc.verdict_line(passed) == "native checks 2/2"


def test_parse_summary_follows_the_summarizer(tmp_path):
    # the parser reads what native_checks_report.py writes today, not only the recorded file
    spec = importlib.util.spec_from_file_location("ncr", ROOT / "tools/ops/native_checks_report.py")
    ncr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ncr)
    for task, rc in (("a_ok", 0), ("b_bad", 3)):
        (tmp_path / f"{task}.txt").write_text(f"task: {task}\nrc: {rc}\n--- first error ---\nerror: x | y\n")
    text, bad = ncr.summarize(ncr.read_results(tmp_path), planned=["a_ok", "b_bad", "c_gone"])
    got = nc.parse_summary(text)
    assert bad == 2 and got["failing"] == ["b_bad", "c_gone"] and got["passed"] == 1 and got["total"] == 3


def test_parse_summary_refuses_a_summary_without_counts():
    with pytest.raises(ValueError):
        nc.parse_summary("# Native checks\n\nnothing here\n")


def test_verdict_line_limits_names():
    res = dict(total=50, passed=5, failed=45, missing=0, failing=[f"c{i}" for i in range(45)])
    line = nc.verdict_line(res, limit=3)
    assert line.endswith("c0, c1, c2 (+42 more)")


def test_pick_run_takes_the_newest_reusable_run_of_the_commit():
    rows = json.loads(fixture("run_list.json"))
    # 5003 is cancelled, 5002 is host-parse, 4990 has a filter, 4999 is another commit: 5001 (failure, a summary)
    assert nc.pick_run(rows, C)["databaseId"] == 5001
    assert nc.pick_run(rows, C, after="2026-12-04T09:30:00Z") is None
    assert nc.pick_run(rows, "b" * 40)["databaseId"] == 4999   # still running: reused
    assert nc.pick_run(rows, "c" * 40) is None


def test_dispatch_argv_is_the_cpu_checks_of_the_commit():
    argv = nc.dispatch_argv(C, "main")
    assert argv[:5] == ["workflow", "run", "native-checks.yml", "--ref", "main"]
    assert {"ref=" + C, "suite=checks", "column=cpu", "filter=*"} <= set(argv)
    # the run-name the workflow gives this dispatch is what pick_run looks for
    wf = (ROOT / ".github/workflows/native-checks.yml").read_text()
    assert 'run-name: "native-checks ${{ inputs.ref }} ${{ inputs.suite || \'all\' }} ${{ inputs.column }} ' \
           '${{ inputs.filter }}"' in wf
    assert "name: native-checks-summary" in wf and nc.ARTIFACT == "native-checks-summary"


def test_run_reuses_a_finished_run_found_on_github(tmp_path):
    gh = FakeGh()
    seen = []
    res = nc.run(C, tmp_path, gh=gh, say=quiet, sleep=quiet, on_run=seen.append)
    assert gh.dispatched() == []
    assert res["run_id"] == "5001" and res["how"] == "found on GitHub" and res["conclusion"] == "failure"
    assert res["failing"] == ["spectral_embed", "umap_layout", "trees_predict"]
    assert seen and seen[0]["run_id"] == "5001" and seen[0]["commit"] == C
    assert (tmp_path / "SUMMARY.md").is_file()


def test_run_resumes_the_recorded_run_and_waits(tmp_path):
    gh = FakeGh(views=("run_view_running.json", "run_view_running.json", "run_view_done.json"))
    slept = []
    res = nc.run(C, tmp_path, gh=gh, say=quiet, sleep=slept.append,
                 recorded=dict(commit=C, run_id="7777", url="u"))
    assert res["run_id"] == "7777" and res["how"] == "recorded"
    assert [c for c in gh.calls if c[:2] == ["run", "list"]] == []    # the record decides; nothing listed
    assert gh.dispatched() == [] and slept == [nc.POLL_SECONDS, nc.POLL_SECONDS]


def test_run_dispatches_when_no_run_of_the_commit_exists(tmp_path):
    gh = FakeGh(rows=[], summary="SUMMARY_pass.md")
    seen = []
    res = nc.run(C, tmp_path, gh=gh, say=quiet, sleep=quiet, on_run=seen.append,
                 recorded=dict(commit="b" * 40, run_id="1"),     # another commit's record is not reused
                 now=lambda shift=0: "2026-12-04T11:58:00Z")
    assert len(gh.dispatched()) == 1 and res["run_id"] == "6000" and res["how"] == "dispatched"
    assert nc.ok(res) and seen[0]["run_id"] == "6000"


def test_redo_dispatches_even_with_a_finished_run(tmp_path):
    gh = FakeGh()
    res = nc.run(C, tmp_path, gh=gh, say=quiet, sleep=quiet, reuse=False, recorded=dict(commit=C, run_id="5001"),
                 now=lambda shift=0: "2026-12-04T11:58:00Z")
    assert len(gh.dispatched()) == 1 and res["run_id"] == "6000"


def test_a_run_without_a_summary_raises(tmp_path):
    gh = FakeGh(summary=None)
    with pytest.raises(RuntimeError):
        nc.run(C, tmp_path, gh=gh, say=quiet, sleep=quiet)


def test_wait_gives_up_after_the_timeout():
    gh = FakeGh(views=("run_view_running.json",))
    t = iter([0, 10, 10_000])
    with pytest.raises(RuntimeError):
        nc.wait(gh, "5001", quiet, quiet, timeout_min=1, poll=1, clock=lambda: next(t))


def test_retryable_read_is_retried():
    answers = [(1, "", "HTTP 502: Bad Gateway"), (0, "[]", "")]
    slept = []
    assert nc._read(lambda args: answers.pop(0), ["run", "list"], slept.append, quiet) == "[]"
    assert slept == [30]
    with pytest.raises(RuntimeError):
        nc._read(lambda args: (1, "", "HTTP 404: Not Found"), ["run", "view"], quiet, quiet)


def test_gpu_submit_argv_and_parse():
    argv = nc.gpu_submit_argv("tools/nvidia_central.sh", "release-gate", C)
    assert argv[:4] == ["bash", "tools/nvidia_central.sh", "submit", "release-gate"]
    assert "NC_TREE=/root/mojolearn-release-gate" in argv and f"NC_EXPECT_COMMIT={C}" in argv
    assert argv[-1] == "tools/ops/native_checks_gpu_job.sh" and (ROOT / argv[-1]).is_file()
    assert nc.parse_gpu_submit(fixture("gpu_submit.log")) == dict(job="nvc1-42",
                                                                  tag="nvc-release-gate-20261204T120001Z-ab12cd")
    assert nc.parse_gpu_submit("") == dict(job=None, tag=None)


# ---------------------------------------------------------------- the release graph and steps
import release  # noqa: E402


def test_every_publish_and_the_rehearsal_need_the_native_checks():
    needs = {n: d for n, _, d, _ in release.STEP_TABLE}
    assert needs["native-checks"] == ["freeze-commit"]          # dispatched at the start, beside the legs
    for publish in release.PUBLISH_STEPS:
        assert "native-checks" in needs[publish], publish
    assert "native-checks" in needs[release.REHEARSAL_STEP]
    assert needs["native-checks-gpu"] == ["gate-boxes"]
    assert "native-checks-gpu" not in [d for p in release.PUBLISH_STEPS for d in needs[p]]   # owed, gates nothing
    assert "native-checks-gpu" in release.AFTER["boxes-down"]


def step_host(tmp_path, candidate, gh_result=None, error=None, redo=""):
    """A bare Release carrying only what the two steps read."""
    r = release.Release.__new__(release.Release)
    import threading
    r._lock = threading.RLock()
    r.args = types.SimpleNamespace(candidate_version="0.9.2.dev0+x" if candidate else "", redo=redo)
    r.dry = False
    r.state = {"commit": C, "steps": {}}
    r.base = tmp_path
    r.save = lambda: None
    r.say = quiet
    r._tl = types.SimpleNamespace()
    calls = []

    def fake_run(commit, out, **kw):
        calls.append(kw)
        kw["on_run"](dict(commit=commit, run_id="5001", url="u", how="found on GitHub"))
        if error:
            raise error
        return dict(gh_result, commit=commit, run_id="5001", url="u", summary=str(Path(out) / "SUMMARY.md"))
    return r, fake_run, calls


def test_release_refuses_on_a_failing_check(tmp_path, monkeypatch):
    res = nc.parse_summary(fixture("SUMMARY_fail.md"))
    r, fake, calls = step_host(tmp_path, candidate=False, gh_result=res)
    monkeypatch.setattr(release.release_native_checks, "run", fake)
    with pytest.raises(release.StepFailed) as exc:
        r.step_native_checks()
    assert "native checks 2/5" in str(exc.value) and "spectral_embed" in str(exc.value)
    assert r.state["native_checks"]["run_id"] == "5001"      # the run id is in the state for a resume


def test_release_passes_on_a_full_pass(tmp_path, monkeypatch):
    r, fake, calls = step_host(tmp_path, candidate=False, gh_result=nc.parse_summary(fixture("SUMMARY_pass.md")))
    monkeypatch.setattr(release.release_native_checks, "run", fake)
    line, data = r.step_native_checks()
    assert line.startswith("native checks 2/2") and data["native_checks"]["run_id"] == "5001"
    assert calls[0]["reuse"] is True


def test_measurement_build_reports_and_does_not_refuse(tmp_path, monkeypatch):
    r, fake, _ = step_host(tmp_path, candidate=True, gh_result=nc.parse_summary(fixture("SUMMARY_fail.md")))
    monkeypatch.setattr(release.release_native_checks, "run", fake)
    line, data = r.step_native_checks()
    assert line.startswith("native checks 2/5; 2 failed, 1 missing: spectral_embed")
    r2, fake2, _ = step_host(tmp_path, candidate=True, error=RuntimeError("runner lost"))
    monkeypatch.setattr(release.release_native_checks, "run", fake2)
    line, data = r2.step_native_checks()
    assert line.startswith("native checks: NO SUMMARY (runner lost)") and data["native_checks"]["run_id"] == "5001"
    r3, fake3, _ = step_host(tmp_path, candidate=False, error=RuntimeError("runner lost"))
    monkeypatch.setattr(release.release_native_checks, "run", fake3)
    with pytest.raises(release.StepFailed):
        r3.step_native_checks()


def test_redo_asks_for_a_new_run(tmp_path, monkeypatch):
    r, fake, calls = step_host(tmp_path, candidate=False, gh_result=nc.parse_summary(fixture("SUMMARY_pass.md")),
                               redo="native-checks")
    monkeypatch.setattr(release.release_native_checks, "run", fake)
    r.step_native_checks()
    assert calls[0]["reuse"] is False


def test_gpu_step_is_owed_without_a_pod_and_submits_with_one(tmp_path, monkeypatch):
    r, _, _ = step_host(tmp_path, candidate=False)
    assert r.step_native_checks_gpu().startswith("owed: no NVIDIA pod held")
    r.state["boxes"] = {"nvidia": {"pod": "nvc1"}}
    monkeypatch.setattr(r, "nvc", lambda: "tools/nvidia_central.sh", raising=False)
    ran = []

    def must(cmd, log=None, what=None, **_):
        ran.append(cmd)
        Path(log).write_text(fixture("gpu_submit.log"))
    monkeypatch.setattr(r, "must", must, raising=False)
    line, data = r.step_native_checks_gpu()
    assert ran and ran[0][2] == "submit" and line.startswith("owed: GPU native checks submitted as nvc1-42 on nvc1")
    assert data["native_checks_gpu"]["tag"] == "nvc-release-gate-20261204T120001Z-ab12cd"


# ---------------------------------------------------------------- the measurement build
import release_candidate  # noqa: E402


def test_candidate_runs_the_native_checks_for_an_a_set_only():
    a = types.SimpleNamespace(pack_here=False, no_apple=False)
    assert "native-checks" in release_candidate.run_steps(a, "", release)
    assert "native-checks" not in release_candidate.run_steps(a, "FOO=1", release)
    a.pack_here = True
    assert "native-checks" not in release_candidate.run_steps(a, "", release)


def test_candidate_line_reads_the_recorded_verdict():
    r = types.SimpleNamespace(state={"failures": {"native-checks": {"error": "gh down"}}},
                              recorded=lambda s: None)
    assert release_candidate.native_checks_line(r) == "native checks: NOT KNOWN (gh down)"
    r = types.SimpleNamespace(state={}, recorded=lambda s: {"result": "native checks 2/5; 2 failed ..."})
    assert release_candidate.native_checks_line(r) == "native checks 2/5; 2 failed ..."
