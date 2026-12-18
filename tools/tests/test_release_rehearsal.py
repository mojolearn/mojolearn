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
    (["bash", "tools/dev_pod.sh", "up"], "rents a machine"),
    (["aws", "ec2", "allocate-hosts", "--instance-type", "mac2.metal"], "creates an Apple machine"),
])
def test_refuses_what_publishes_tags_or_rents(argv, why):
    with pytest.raises(RR.Red, match="refused: .*%s; the rehearsal never does" % re.escape(why)):
        RR.refuse_forbidden(argv)


@pytest.mark.parametrize("argv", [
    ["gh", "workflow", "run", "matlab-toolbox.yml", "--ref", "lane/x", "-f", "tag=t", "-f", "trial=true"],
    ["cargo", "publish", "--dry-run", "--workspace"],
    ["gh", "api", "repos/a/b/environments"],
    ["gh", "run", "rerun", "1", "--failed"],
    ["git", "worktree", "add", "--detach", "/x", "abc"],
])
def test_allows_what_the_rehearsal_runs(argv):
    RR.refuse_forbidden(argv)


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
    src = (ROOT / "tools" / "release_capi.py").read_text()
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


def test_not_acquired_names_only_jobs_without_a_runner():
    jobs = [{"databaseId": 1, "name": "mac", "conclusion": "cancelled"},
            {"databaseId": 2, "name": "linux", "conclusion": "failure"},
            {"databaseId": 3, "name": "ok", "conclusion": "success"}]
    notes = {1: [RR.NOT_ACQUIRED + " within 24h"], 2: ["Process completed with exit code 1."]}
    assert RR.not_acquired(jobs, notes) == ["mac"]
    assert RR.not_acquired(jobs, {}) == []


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
    for name in ("julia-registration", "go-module"):
        row = RR.run_one(name, ctx(tmp_path, version=RC.read_versions()["source"]))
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


def test_main_writes_the_table_and_exits_red(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path)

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
    monkeypatch.setattr(RR, "run_units", lambda *a, **k: pytest.fail("--plan ran a unit"))
    assert RR.main(["--plan", "--version", "9.9.9"]) == 0
    text = capsys.readouterr().out
    assert "matlab-trial" in text and "remote" in text and "input linux    none" in text
    assert not (tmp_path / "release").exists()
