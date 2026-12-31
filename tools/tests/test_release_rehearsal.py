# SPDX-License-Identifier: Apache-2.0
"""THE RELEASE REHEARSAL (tools/release_rehearsal.py, lane w502): the guard that refuses publishing, tagging and renting;
the readers of the workflows; the inputs found in the release tool's state; the pools (one heavy unit at a time, at most
four light ones); the table and the exit status; the refusals, asserted by message. No network, no gh, no box: small
trees in tmp and fake units.

    python3 -m pytest -q tools/tests/test_release_rehearsal.py
"""
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools"), str(ROOT / "tools" / "ops")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import release_capi as RC  # noqa: E402
import release_rehearsal as RR  # noqa: E402

WF = ROOT / ".github" / "workflows"


def ctx(tmp_path, branch="lane/x", inputs=None, version="0.9.1"):
    return RR.Context(version, tmp_path / "out", "a" * 40, branch, inputs or {})


# ---------------------------------------------------------------- the guard
@pytest.mark.parametrize("argv,why", [
    (["gh", "release", "create", "v1"], "creates or changes a GitHub release"),
    (["gh", "release", "upload", "t", "f"], "creates or changes a GitHub release"),
    (["gh", "workflow", "run", "release-provenance.yml", "--ref", "x"], "dispatches a publishing workflow"),
    (["gh", "workflow", "run", "published-check.yml"], "dispatches a publishing workflow"),
    (["gh", "api", "repos/a/b/releases", "-X", "POST"], "changes the repository through the API"),
    (["gh", "api", "repos/a/b/releases", "-f", "tag_name=x"], "changes the repository through the API"),
    (["git", "push", "origin", "HEAD"], "pushes or tags"),
    (["git", "tag", "v1"], "pushes or tags"),
    (["cargo", "publish", "-p", "mojolearn"], "uploads a crate to crates.io"),
    (["twine", "upload", "x.whl"], "uploads to PyPI"),
    (["bash", "tools/nvidia_central.sh", "up", "1"], "rents, extends or releases a machine"),
    (["bash", "tools/cpu_central.sh", "extend", "60"], "rents, extends or releases a machine"),
    (["bash", "tools/do_amd_steward.sh", "up"], "rents, extends or releases a machine"),
    (["bash", "tools/dev_pod.sh", "up"], "rents, extends or releases a machine"),
    (["aws", "ec2", "allocate-hosts", "--instance-type", "mac2.metal"], "creates an Apple machine"),
    # (audit w502a) what the old deny-list let through
    (["gh", "api", "repos/a/b/releases", "--method", "POST"], "changes the repository through the API"),
    (["gh", "api", "repos/a/b/git/refs", "--method=PATCH"], "changes the repository through the API"),
    (["gh", "api", "-XDELETE", "repos/a/b/git/refs/tags/v1"], "changes the repository through the API"),
    (["gh", "api", "graphql", "--raw-field", "query=mutation{}"], "changes the repository through the API"),
    (["gh", "api", "repos/a/b/dispatches", "--input", "x.json"], "changes the repository through the API"),
    (["bash", "-c", "gh release create v1"], "runs a shell with options the guard does not read"),
    (["sh", "-c", "git push origin HEAD"], "runs a shell with options the guard does not read"),
    (["env", "X=1", "gh", "release", "create", "v1"], "runs a command inside `env`"),
    (["pixi", "run", "twine", "upload", "x"], "runs a command inside `pixi`"),
    (["python3", "-m", "twine", "upload", "x"], "runs a command inside `python3`"),
    (["bash", "tools/cpu_central.sh", "up"], "rents, extends or releases a machine"),
    (["bash", "tools/nvidia_central.sh", "submit", "release-gate", "x"], "rents, extends or releases a machine"),
    (["bash", "tools/do_amd_steward.sh", "run", "p", "o", "c"], "rents, extends or releases a machine"),
    (["runpodctl", "create", "pod"], "rents, extends or releases a machine"),
    (["doctl", "compute", "droplet", "create"], "rents, extends or releases a machine"),
    (["ssh", "root@box", "true"], "rents, extends or releases a machine"),
    (["scw", "instance", "server", "create"], "creates an Apple machine"),
    (["sh", "tools/dataset_store.sh", "push"], "runs tools/dataset_store.sh other than release-job or release-keys"),
    (["sh", "tools/dataset_store.sh", "stage-release", "-p 22 root@x"],
     "runs tools/dataset_store.sh other than release-job or release-keys"),
    (["bash", "tools/ops/some_other.sh"], "runs a script the rehearsal does not run"),
    (["bash", "tools/ops/install_checks.sh", "mojo"], "runs the install checks for other than one of"),
    (["bash", "tools/ops/install_checks.sh"], "runs the install checks for other than one of"),
    (["bash", "tools/ops/job_preflight.sh", "/t", "/t/tools/other_job.sh", ""], "runs the job preflight on a job other"),
    (["gh", "workflow", "run", "fast-trial.yml", "--ref", "x"], "dispatches a workflow the rehearsal does not run"),
    (["gh", "workflow", "run", "matlab-toolbox.yml", "--ref", "x", "-f", "tag=t"],
     "dispatches the MATLAB toolbox workflow without `-f trial=true`"),
    (["gh", "run", "cancel", "1"], "is a gh command the rehearsal does not run"),
    (["gh", "run", "rerun", "1"], "is a gh command the rehearsal does not run"),
    (["gh", "release", "view", "v1"], "is a gh release command the rehearsal does not run"),
    (["gh", "secret", "list"], "is a gh command the rehearsal does not run"),
    (["git", "-C", "/x", "push"], "pushes or tags"),
    (["git", "worktree", "prune"], "touches a worktree that is not the rehearsal's own"),
    (["git", "worktree", "remove", "--force", "/home/u/mojolearn-wt/other"], "touches a worktree that is not"),
    (["git", "commit", "-m", "x"], "is a git command the rehearsal does not run"),
    (["cargo", "publish", "--dry-run", "--workspace"], "runs cargo directly"),
    (["brew", "install", "x"], "changes Homebrew"),
    (["curl", "-X", "POST", "https://x"], "is not a command the rehearsal runs"),
    (["rclone", "copy", "a", "r2:b"], "is not a command the rehearsal runs"),
    (["rm", "-rf", "/"], "is not a command the rehearsal runs"),
])
def test_refuses_what_publishes_tags_or_rents(argv, why):
    with pytest.raises(RR.Red, match="refused: .*%s.*; the rehearsal never does" % re.escape(why)):
        RR.refuse_forbidden(argv)


@pytest.mark.parametrize("argv", [
    ["gh", "workflow", "run", "matlab-toolbox.yml", "--repo", "a/b", "--ref", "lane/x", "-f", "tag=t", "-f",
     "trial=true"],
    ["gh", "workflow", "run", "verify-smoke.yml", "--ref", "lane/x", "-f", "ref=" + "a" * 40],
    ["gh", "api", "repos/a/b/environments"],
    ["gh", "api", "user"],
    ["gh", "api", "-X", "GET", "repos/a/b/immutable-releases"],
    ["gh", "auth", "status"],
    ["gh", "run", "list", "--repo", "a/b", "--workflow", "matlab-toolbox.yml"],
    ["gh", "run", "view", "1", "--repo", "a/b", "--log-failed"],
    ["gh", "run", "rerun", "1", "--failed", "--repo", "a/b"],
    ["git", "rev-parse", "@{u}"],
    ["git", "-C", "/x", "rev-parse", "HEAD"],
    ["git", "worktree", "add", "--force", "--detach", "/e/release/9.9.9/rehearsal-abc/gate-tree", "abc"],
    ["git", "worktree", "remove", "--force", "/e/release/9.9.9/rehearsal-abc/gate-tree"],
    ["bash", "-n", "/t/tools/release_core_columns.py"],
    ["bash", "tools/ops/install_checks.sh", "rust"],
    ["sh", "tools/dataset_store.sh", "release-job", "release_core_columns.py", "CORE_THEN_GATE=1"],
    ["sh", "tools/dataset_store.sh", "release-keys"],
    ["bash", "tools/ops/job_preflight.sh", "/t", "/t/tools/release_core_columns.py", "", "A=1"],
    ["brew", "config"],
    ["brew", "doctor"],
])
def test_allows_what_the_rehearsal_runs(argv):
    RR.refuse_forbidden(argv)


def test_the_smoke_module_runs_gh_through_the_guard():
    with pytest.raises(RR.Red, match="creates or changes a GitHub release"):
        RR.GuardedSubprocess().run(["gh", "release", "create", "v1"])
    assert RR.GuardedSubprocess().PIPE is RR.subprocess.PIPE


def test_sh_kills_the_whole_process_group_at_the_deadline(tmp_path, monkeypatch):
    # (a child that starts a grandchild holding the output pipes: only the group's kill ends both)
    monkeypatch.setattr(RR, "refuse_forbidden", lambda argv: None)
    code = ("import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            "time.sleep(60)")
    start = time.time()
    rc, text = RR.sh([sys.executable, "-c", code], tmp_path / "l.log", timeout=1)
    assert rc == 124 and "its process group killed" in text
    assert time.time() - start < 20


def test_clean_env_holds_no_credential(monkeypatch):
    for k in ("CARGO_REGISTRY_TOKEN", "R2_SECRET_ACCESS_KEY", "GH_TOKEN", "GITHUB_TOKEN", "AWS_ACCESS_KEY_ID",
              "TWINE_PASSWORD", "HOMEBREW_GITHUB_API_TOKEN", "RUNPOD_API_KEY"):
        monkeypatch.setenv(k, "secret-value")
    monkeypatch.setenv("MOJOLEARN_KEEP", "1")
    env = RR.clean_env(EXTRA="x")
    assert "secret-value" not in env.values()
    assert env["MOJOLEARN_KEEP"] == "1" and env["EXTRA"] == "x"


def test_install_check_gets_no_credential_and_passes_the_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(RR.sys, "platform", "darwin")
    monkeypatch.setattr(RR.shutil, "which", lambda c: "/bin/" + c)
    monkeypatch.setenv("CARGO_REGISTRY_TOKEN", "secret-value")
    seen = {}

    def fake_sh(argv, log, env=None, **k):
        RR.refuse_forbidden(argv)
        seen["argv"], seen["env"] = argv, env
        return 0, ""
    monkeypatch.setattr(RR, "sh", fake_sh)
    c = ctx(tmp_path, inputs={"macos": (tmp_path / "d", tmp_path / "n", "c" * 40)})
    RR.run_one("install-rust", c)
    assert seen["argv"] == ["bash", "tools/ops/install_checks.sh", "rust"]
    assert "CARGO_REGISTRY_TOKEN" not in seen["env"] and seen["env"]["INSTALL_DIST"] == str(tmp_path / "d")


def test_no_unit_compiles_mojo_and_compiling_checks_are_heavy():
    assert "install-mojo" not in RR.UNITS
    for lang in ("rust", "julia", "r", "lean", "go", "brew", "cpp", "matlab"):
        assert RR.UNITS["install-" + lang][0] == RR.HEAVY, lang


def test_sh_refuses_before_running(tmp_path):
    log = tmp_path / "l.log"
    with pytest.raises(RR.Red, match="pushes or tags"):
        RR.sh(["git", "push"], log)
    assert not log.exists()


# ---------------------------------------------------------------- the workflows
def test_dispatch_inputs_reads_the_on_block():
    text = "on:\n  workflow_dispatch:\n    inputs:\n      tag:\n        description: x\n        required: true\n" \
           "      trial:\n        type: boolean\n        required: false\n  push:\n    branches: [main]\njobs:\n  a:\n"
    assert RR.dispatch_inputs(text) == {"tag": True, "trial": False}
    assert RR.dispatch_inputs("on:\n  push:\njobs:\n") is None
    assert RR.dispatch_inputs("on: [push, workflow_dispatch]\n") == {}
    assert RR.dispatch_inputs("on:\n  workflow_dispatch:\n  push:\n") == {}


def test_workflow_inputs_cover_every_gh_run_of_the_release_tool():
    src = RC.source()
    calls = re.findall(r'gh_run\("([\w.-]+)",\s*\{([^}]*)\}', src)
    assert calls, "release_capi.py dispatches through gh_run"
    table = RR.workflow_inputs()
    for wf, body in calls:
        assert wf in table, wf
        assert set(re.findall(r'"(\w+)":', body)) <= table[wf], wf


def test_checkout_workflows_declare_what_the_release_passes():
    """The local half of the `workflows` unit, so a renamed input fails the tool tests too."""
    for wf, passed in RR.workflow_inputs().items():
        declared = RR.dispatch_inputs((WF / wf).read_text())
        assert declared is not None, wf
        assert passed <= set(declared), (wf, passed - set(declared))
        assert {k for k, req in declared.items() if req} <= passed, wf


def test_pypi_environments_of_the_provenance_workflow():
    names = RR.pypi_environments((WF / "release-provenance.yml").read_text())
    for t in ("pypi", "testpypi"):
        for suffix in ("", "-core", "-nvidia", "-amd"):
            assert t + suffix in names
    assert len(names) == 8


def test_not_acquired_names_only_macos_jobs_without_a_runner():
    jobs = [{"databaseId": 1, "name": "mex and tests (maca64)", "conclusion": "cancelled"},
            {"databaseId": 2, "name": "mex and tests (glnxa64)", "conclusion": "failure"},
            {"databaseId": 3, "name": "ok", "conclusion": "success"},
            {"databaseId": 4, "name": "package (the .mltbx)", "conclusion": "cancelled"}]
    notes = {1: [RR.NOT_ACQUIRED + " within 24h"], 2: ["Process completed with exit code 1."],
             4: [RR.NOT_ACQUIRED + " within 24h"]}
    assert RR.not_acquired(jobs, notes) == ["mex and tests (maca64)"]
    assert RR.not_acquired(jobs, {}) == []


def _iso(seconds_ago):
    return (RR.dt.datetime.now(RR.dt.timezone.utc) - RR.dt.timedelta(seconds=seconds_ago)).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def test_find_trial_takes_only_this_dispatch_and_refuses_two():
    since = RR.dt.datetime.now(RR.dt.timezone.utc) - RR.dt.timedelta(seconds=30)
    tag = "gate-inputs-9.9.9-abcdefabcdef"
    runs = [{"databaseId": 1, "createdAt": _iso(3600), "displayTitle": "matlab-toolbox TRIAL %s " % tag},
            {"databaseId": 2, "createdAt": _iso(0), "displayTitle": "matlab-toolbox %s " % tag},
            {"databaseId": 3, "createdAt": _iso(0), "displayTitle": "matlab-toolbox TRIAL %sx R2025a" % tag}]
    assert RR.find_trial(runs, tag, since) is None
    runs.append({"databaseId": 4, "createdAt": _iso(0), "displayTitle": "matlab-toolbox TRIAL %s R2025a" % tag})
    assert RR.find_trial(runs, tag, since) == "4"
    runs.append({"databaseId": 5, "createdAt": _iso(0), "displayTitle": "matlab-toolbox TRIAL %s" % tag})
    with pytest.raises(RR.Red, match="2 matlab-toolbox TRIAL .* the rehearsal cannot tell which is its own"):
        RR.find_trial(runs, tag, since)
    # (lane w505) with the dispatch's token, only the run whose run-name ends with it is its own
    runs.append({"databaseId": 6, "createdAt": _iso(0), "displayTitle": "matlab-toolbox TRIAL %s R2024b 0a1b2c" % tag})
    assert RR.find_trial(runs, tag, since, "0a1b2c") == "6"
    assert RR.find_trial(runs, tag, since, "ffffff") is None


def _fake_github(monkeypatch, views, artifacts=("mltbx-trial-result", "mltbx")):
    """gh_json and sh as GitHub would answer the trial: the run list, the VIEWS in order, a macOS job's annotation."""
    calls, views = [], iter(views)
    tag = "gate-inputs-9.9.9-abcdefabcdef"

    def gh_json(argv, log):
        RR.refuse_forbidden(["gh", *argv])
        calls.append(argv)
        if argv[:2] == ["api", "user"]:
            return {"login": "me"}
        if argv[:2] == ["run", "list"]:
            # (lane w505) the run-name ends with the dispatch's token (matlab-toolbox.yml `token`); an older run of the
            # same tag by this user carries another
            dispatch = next(c for c in calls if c[:3] == ["gh", "workflow", "run"])
            token = dispatch[dispatch.index("-f", dispatch.index("trial=true")) + 1].split("=", 1)[1]
            return [{"databaseId": 5, "createdAt": _iso(0), "displayTitle": "matlab-toolbox TRIAL %s R2024b %s" % (
                        tag, token)},
                    {"databaseId": 6, "createdAt": _iso(0), "displayTitle": "matlab-toolbox TRIAL %s R2024b other1" % tag},
                    {"databaseId": 4, "createdAt": _iso(7200), "displayTitle": "matlab-toolbox TRIAL %s " % tag}]
        if argv[:2] == ["run", "view"]:
            return next(views)
        if argv[1].endswith("/annotations"):
            return [{"message": RR.NOT_ACQUIRED + " within 24h"}] if argv[1].split("/")[-2] == "7" else \
                [{"message": "Process completed with exit code 1."}]
        if argv[1].endswith("/artifacts"):
            return {"artifacts": [{"name": n} for n in artifacts]}
        raise AssertionError(argv)

    def sh(argv, log, **k):
        RR.refuse_forbidden(argv)
        calls.append(argv)
        return 0, ""
    monkeypatch.setattr(RR, "gh_json", gh_json)
    monkeypatch.setattr(RR, "sh", sh)
    monkeypatch.setattr(RR.time, "sleep", lambda s: None)
    return calls, tag


MAC_IDLE = {"databaseId": 7, "name": "mex and tests (maca64)", "conclusion": "cancelled"}
LINUX_OK = {"databaseId": 8, "name": "mex and tests (glnxa64)", "conclusion": "success"}


def test_matlab_trial_reruns_an_idle_mac_job_and_reads_the_new_attempt(tmp_path, monkeypatch):
    first = {"status": "completed", "conclusion": "failure", "attempt": 1, "jobs": [MAC_IDLE, LINUX_OK]}
    calls, tag = _fake_github(monkeypatch, [
        first, first,   # (the rerun's attempt 2 not shown yet: waited on, never rerun again)
        {"status": "completed", "conclusion": "success", "attempt": 2,
         "jobs": [dict(MAC_IDLE, databaseId=9, conclusion="success"), LINUX_OK]}])
    row = RR.run_one("matlab-trial", ctx(tmp_path, inputs={"gate_tag": tag}))
    assert row["status"] == RR.GREEN, row
    assert row["line"] == "run 5 green (attempt 2; 1 runner reruns; artifact mltbx-trial-result)"
    assert [c for c in calls if c[:2] == ["gh", "run"]] == [["gh", "run", "rerun", "5", "--failed", "--repo", RC.REPO]]
    dispatch = next(c for c in calls if c[:3] == ["gh", "workflow", "run"])
    assert ["-f", "trial=true"] == dispatch[-4:-2] and dispatch[dispatch.index("--ref") + 1] == "lane/x"
    assert dispatch[-2] == "-f" and dispatch[-1].startswith("token=") and len(dispatch[-1]) == len("token=") + 12
    listing = next(c for c in calls if c[:2] == ["run", "list"])
    assert listing[listing.index("--user") + 1] == "me"


def test_matlab_trial_never_reruns_a_linux_red(tmp_path, monkeypatch):
    linux_red = dict(LINUX_OK, conclusion="failure", steps=[{"name": "forms test", "conclusion": "failure"}])
    calls, tag = _fake_github(monkeypatch, [
        {"status": "completed", "conclusion": "failure", "attempt": 1, "jobs": [MAC_IDLE, linux_red]}])
    row = RR.run_one("matlab-trial", ctx(tmp_path, inputs={"gate_tag": tag}))
    assert row["status"] == RR.RED and "mex and tests (glnxa64): forms test" in row["line"]
    assert not [c for c in calls if c[:3] == ["gh", "run", "rerun"]]


def test_matlab_trial_mac_red_in_a_green_run_is_red(tmp_path, monkeypatch):
    mac_red = dict(MAC_IDLE, databaseId=6, conclusion="failure")
    _calls, tag = _fake_github(monkeypatch, [
        {"status": "completed", "conclusion": "success", "attempt": 1, "jobs": [mac_red, LINUX_OK]}])
    row = RR.run_one("matlab-trial", ctx(tmp_path, inputs={"gate_tag": tag}))
    assert row["status"] == RR.RED and "the release would ship the toolbox for Linux only" in row["line"]


def test_matlab_trial_refuses_the_gate_artifact(tmp_path, monkeypatch):
    _calls, tag = _fake_github(monkeypatch, [
        {"status": "completed", "conclusion": "success", "attempt": 1, "jobs": [LINUX_OK]}],
        artifacts=("mltbx-result", "mltbx"))
    row = RR.run_one("matlab-trial", ctx(tmp_path, inputs={"gate_tag": tag}))
    assert row["status"] == RR.RED and "a trial's result is mltbx-trial-result, never mltbx-result" in row["line"]


# ---------------------------------------------------------------- the inputs
def _dist(d, version, sums=True):
    d.mkdir(parents=True, exist_ok=True)
    (d / ("mojolearn_core-%s-py3-none-manylinux_2_34_x86_64.whl" % version)).write_text("w")
    if sums:
        (d / "SHA256SUMS").write_text("x  w\n")


def test_find_inputs_takes_the_newest_green_build_of_the_version(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path)
    c1, c2, c3 = "1" * 40, "2" * 40, "3" * 40
    rel = tmp_path / "release" / "9.9.9"
    rel.mkdir(parents=True)
    (rel / "capi-state.json").write_text(json.dumps({"commit": c1, "steps": {}, "gate_assets": {"x": "y"}}))
    _dist(rel / c1[:12] / "dist" / "linux", "9.9.9")
    for d, f in (("dist/macos", "SHA256SUMS"), ("native/macos", "NATIVE-SHA256SUMS")):
        (rel / c1[:12] / d).mkdir(parents=True)
        (rel / c1[:12] / d / f).write_text("")
    time.sleep(0.02)
    for c, version, status in ((c2, "9.9.9", "done"), (c3, "9.9.8", "done")):
        mb = tmp_path / "measurement-builds" / c[:12]
        mb.mkdir(parents=True)
        (mb / "capi-state.json").write_text(json.dumps({"commit": c, "steps": {"build-linux": {"status": status}}}))
        _dist(mb / c[:12] / "dist" / "linux", version)
    got = RR.find_inputs("9.9.9")
    assert got["linux"][1] == c2 and "measurement build" in got["linux"][2]
    assert got["macos"][2] == c1
    assert got["gate_tag"] == "gate-inputs-9.9.9-%s" % c1[:12]
    assert RR.find_inputs("9.9.7") == {"linux": None, "macos": None, "gate_tag": None}
    # an unreadable release state is a sentence, never a traceback
    (tmp_path / "release" / "9.9.6").mkdir(parents=True)
    (tmp_path / "release" / "9.9.6" / "capi-state.json").write_text("{not json")
    got = RR.find_inputs("9.9.6")
    assert got["macos"] is None and got["state"].startswith("the release state of 9.9.6 is unreadable")
    row = RR.run_one("install-r", ctx(tmp_path, inputs=got))
    assert row["status"] in (RR.RED, RR.ELSEWHERE) and "crashed" not in row["line"]


# ---------------------------------------------------------------- units, refusals by message
def test_release_tool_preflight_refuses_without_w501_hook(tmp_path, monkeypatch):
    monkeypatch.delattr(RC, "preflight", raising=False)
    row = RR.run_one("release-tool-preflight", ctx(tmp_path))
    assert row["status"] == RR.RED
    assert "needs w501's hook preflight(version)" in row["line"]


def test_release_tool_preflight_reports_red_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "preflight", lambda v: [("build-linux", True, "ok"), ("crates", False, "no cargo")],
                        raising=False)
    row = RR.run_one("release-tool-preflight", ctx(tmp_path))
    assert row["status"] == RR.RED and row["line"] == "crates: no cargo"


@pytest.mark.parametrize("name", ["git-ref", "verify-smoke", "matlab-trial"])
def test_detached_checkout_is_refused_for_dispatch(tmp_path, name):
    row = RR.run_one(name, ctx(tmp_path, branch="HEAD"))
    assert row["status"] == RR.RED and row["line"].startswith("detached checkout: the GitHub units dispatch from a")


def test_remote_units_name_the_missing_input(tmp_path):
    assert "no Linux wheels of 0.9.1" in RR.run_one("verify-smoke", ctx(tmp_path))["line"]
    assert "no gate-inputs tag of 0.9.1" in RR.run_one("matlab-trial", ctx(tmp_path))["line"]


def test_cargo_credential(tmp_path, monkeypatch):
    monkeypatch.setattr(RR.shutil, "which", lambda c: "/bin/" + c)
    monkeypatch.setattr(RC, "cargo_credential_source", lambda: None)
    assert RR.run_one("cargo-credential", ctx(tmp_path))["line"] == \
        "cargo finds no crates.io credential (docs/release/RUST.md)"
    monkeypatch.setattr(RC, "cargo_credential_source", lambda: "cargo's credential provider cargo:macos-keychain (x)")
    assert RR.run_one("cargo-credential", ctx(tmp_path))["status"] == RR.GREEN


def test_box_keys_by_mode_and_presence(tmp_path, monkeypatch):
    files = []
    for _name, var, _default in RR.KEY_FILES:
        f = tmp_path / var
        f.write_text("secret")
        f.chmod(0o600)
        monkeypatch.setenv(var, str(f))
        files.append(f)
    assert RR.run_one("box-keys", ctx(tmp_path))["status"] == RR.GREEN
    files[0].chmod(0o644)
    files[1].unlink()
    line = RR.run_one("box-keys", ctx(tmp_path))["line"]
    assert "is readable by others (mode 644; chmod 600)" in line and "no %s" % files[1] in line


def test_julia_and_go_preconditions_of_this_checkout(tmp_path):
    import check_versions   # (a development build's preconditions are those of the release it leads to)
    for name in ("julia-registration", "go-module"):
        row = RR.run_one(name, ctx(tmp_path, version=check_versions.release_of(RC.read_versions()["source"])))
        assert row["status"] == RR.GREEN, row


def test_julia_preconditions_name_each_problem(tmp_path, monkeypatch):
    pkg = tmp_path / "julia" / "Mojolearn.jl"
    pkg.mkdir(parents=True)
    (pkg / "Project.toml").write_text('name = "Mojo.jl"\nuuid = "x"\nversion = "1.0.0-rc1"\n[deps]\n'
                                      'Dates = "ade2ca70-3891-5945-98fb-dc099432e06a"\n[compat]\njulia = ">= 1.9"\n')
    monkeypatch.setattr(RR, "ROOT", tmp_path)
    line = RR.run_one("julia-registration", ctx(tmp_path))["line"]
    for words in ("name 'Mojo.jl'", "uuid 'x' is not a UUID", "has prerelease or build data", "no [compat] for Dates",
                  "[compat] julia = '>= 1.9' has no upper bound", "no LICENSE", "no test/runtests.jl",
                  "no packaging/julia/Artifacts.toml.in"):
        assert words in line, words


def test_install_unit_without_toolchain_or_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(RR.sys, "platform", "darwin")
    monkeypatch.setattr(RR.shutil, "which", lambda c: None)
    row = RR.run_one("install-r", ctx(tmp_path))
    assert row["status"] == RR.ELSEWHERE and row["line"] == "no R on PATH"
    monkeypatch.setattr(RR.shutil, "which", lambda c: "/bin/" + c)
    row = RR.run_one("install-r", ctx(tmp_path))
    assert row["status"] == RR.RED and "no macOS wheels and native archives of 0.9.1" in row["line"]


def test_every_unit_says_what_it_proves_and_what_only_the_release_proves():
    for name, (kind, fn) in RR.UNITS.items():
        assert kind in (RR.HEAVY, RR.LIGHT, RR.REMOTE), name
        assert "PROVES:" in (fn.__doc__ or "") and "ONLY THE RELEASE:" in fn.__doc__, name


# ---------------------------------------------------------------- the pools, the table, the exit status
def test_pools_run_one_heavy_at_a_time_and_at_most_four_light(tmp_path, monkeypatch):
    lock, now, peak = threading.Lock(), {"heavy": 0, "light": 0}, {"heavy": 0, "light": 0}

    def make(kind):
        def fn(c, log):
            """PROVES: x. ONLY THE RELEASE: y."""
            with lock:
                now[kind] += 1
                peak[kind] = max(peak[kind], now[kind])
            time.sleep(0.05)
            with lock:
                now[kind] -= 1
            return kind
        return fn
    units = {"h%d" % i: (RR.HEAVY, make("heavy")) for i in range(4)}
    units.update({"l%d" % i: (RR.LIGHT, make("light")) for i in range(9)})
    monkeypatch.setattr(RR, "UNITS", units)
    rows = RR.run_units(list(units), ctx(tmp_path), light_workers=16)
    assert [r["unit"] for r in rows] == list(units)
    assert peak["heavy"] == 1 and 1 < peak["light"] <= RR.LIGHT_MAX


def _no_git(monkeypatch):
    """main's HEAD and branch without running git."""
    monkeypatch.setattr(RC, "git", lambda *a, **k: "lane/x" if "--abbrev-ref" in a else "a" * 40)


def test_main_writes_the_table_and_exits_red(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path)
    _no_git(monkeypatch)

    def green(c, log):
        return "fine"

    def red(c, log):
        raise RR.Red("broken")

    def away(c, log):
        raise RR.NotHere("no tool")

    def crash(c, log):
        raise KeyError("k")
    monkeypatch.setattr(RR, "UNITS", {"a": (RR.LIGHT, green), "b": (RR.LIGHT, red), "c": (RR.HEAVY, away),
                                      "d": (RR.LIGHT, crash)})
    assert RR.main(["--version", "9.9.9"]) == 1
    out = next((tmp_path / "release" / "9.9.9").glob("rehearsal-*"))
    rows = [ln.split("\t") for ln in (out / "rehearsal.tsv").read_text().splitlines()[1:]]
    assert [(r[0], r[1]) for r in rows] == [("a", "green"), ("b", "red"), ("c", "not on this machine"), ("d", "red")]
    assert rows[3][4] == "crashed: KeyError: 'k'"
    assert "result: red: 2 unit(s)" in (out / "REHEARSAL.md").read_text()
    monkeypatch.setattr(RR, "UNITS", {"a": (RR.LIGHT, green), "c": (RR.HEAVY, away)})
    assert RR.main(["--version", "9.9.9"]) == 0


def test_only_refuses_unknown_units(capsys):
    with pytest.raises(SystemExit) as e:
        RR.main(["--only", "gh-auth,nope"])
    assert e.value.code == 2
    assert "unknown unit(s) nope; the units: " in capsys.readouterr().err


def test_plan_runs_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path)
    _no_git(monkeypatch)
    monkeypatch.setattr(RR, "run_units", lambda *a, **k: pytest.fail("--plan ran a unit"))
    assert RR.main(["--plan", "--version", "9.9.9"]) == 0
    text = capsys.readouterr().out
    assert "matlab-trial" in text and "remote" in text and "input linux    none" in text
    assert not (tmp_path / "release").exists()


def test_the_dry_submit_takes_the_release_tools_own_gate_words(tmp_path, monkeypatch):
    """(lane w505) one definition of the gate's job words, tools/release_capi.py Release.gate_env (every part asked):
    with no frozen release of the version, a Release of it held in memory at HEAD (nothing saved)."""
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path)
    c = ctx(tmp_path, version="9.9.9")
    words = dict(w.split("=", 1) for w in RR.gate_words(c, "nvidia"))
    assert words["CAPI_CANDIDATE_TAG"] == "gate-linux-9.9.9-" + "a" * 12 and words["CORE_COLUMNS"] == "cuda"
    assert words["CAPI_FAST_CHECKS"] == "a" * 40 and words["CAPI_INSTALL_LINKED"] == "1"
    assert dict(w.split("=", 1) for w in RR.gate_words(c, "amd"))["CORE_COLUMNS"] == "hip"
    assert not (tmp_path / "release").exists()
