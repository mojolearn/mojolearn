"""Tool tests for tools/release_tool/status.py: where a release stands (--status), the kinds of a failure, the record of
step durations and the cost lines of --plan. Nothing runs: the state is written by hand as tools/release_capi.py leaves
it, under a temporary evidence directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import release_capi as RC  # noqa: E402
from release_tool import status as ST  # noqa: E402

VERSION, COMMIT, OLD = "0.9.2", "d" * 40, "c" * 40
GPU = "NVIDIA L40S, 550.54"


def _release(tmp_path, monkeypatch, **args):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    base = dict(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="", retry="", plan=False,
                status=True, refreeze=False, record_all=False, crates=False, fast_pass=False)
    base.update(args)
    r = RC.Release(argparse.Namespace(**base))
    r.state["commit"] = COMMIT
    return r


def _step(status, line, **more):
    return dict(more, status=status, line=line, at="2026-12-18T16:15:00Z", began=more.pop("began", "2026-12-18T15:30:00Z"))


def _row(lines, device, part):
    # the part is the row's second column (a step's own line, quoted in another row's detail, may name a part too)
    hit = [ln for ln in lines if ln.startswith(device) and ln[len(device):].lstrip().startswith(part)]
    assert len(hit) == 1, (device, part, lines)
    return hit[0]


def test_the_words_of_a_step_say_its_state_and_the_kind_of_a_failure():
    assert ST.state_of(None) == ("NOT STARTED", "pending") and ST.state_of(None, asked=False)[0] == "NOT ASKED"
    assert ST.state_of(_step("done", "skipped (no --publish)"))[0] == "NOT ASKED"
    assert ST.state_of(_step("done", "green (tag)")) == ("PASSED", "")
    assert ST.state_of(_step("owed", "build submitted as cpc1-0042 on the CPU box; rerun the release to read it"))[0] == "RUNNING"
    assert ST.state_of(_step("owed", "the audit has not passed"))[0] == "WAITING"
    assert ST.state_of(_step("owed", "the CPU column verified with 3 lane(s) that have no recorded reference"))[0] == "NEEDS YOU"
    assert ST.state_of(_step("failed", "x", kind="test")) == ("FAILED", "test")
    # a step that named no kind: read from its words
    for line, kind in (("matlab-toolbox.yml run 5 ended failure: The job was not acquired by Runner of type hosted", "infrastructure"),
                       ("the brew install check exited 1 | CAUSE: this Mac's Command Line Tools are older", "dependency"),
                       ("cpc1-0002 red: the fast check programs did not compile for sm_80", "compilation"),
                       ("the fast pass on nvidia (j) is red", "test"),
                       ("the Apple column (tools/ops/core_verify_column.sh --target metal) exited 1", "product")):
        assert ST.kind_of("failed", line) == kind, line
    assert ST.kind_of("owed", "anything") == "pending" and set(ST.KINDS) >= {"product", "test", "compilation",
                                                                              "infrastructure", "dependency", "pending"}
    assert (ST.span(45), ST.span(712), ST.span(6913)) == ("45 s", "12 min", "1 h 55 min")
    assert ST.elapsed(_step("done", "x")) == "45 min" and ST.elapsed({}) == ""


def test_one_red_fast_check_reads_as_everything_else_passed(tmp_path, monkeypatch):
    """The question of 2026-12-18, answered by one screen: NVIDIA identical passed on both columns, the smoke and the
    linked languages passed, 30 of 31 fast checks passed and are kept; one check failed, and it is a test failure."""
    r = _release(tmp_path, monkeypatch)
    tag = "nvc-release-gate-1"
    r.state["steps"] = {
        "freeze-commit": _step("done", "frozen at %s" % COMMIT),
        "build-linux": _step("done", "cpc1-0002 green; 4 Linux wheels"),
        "stage-linux": _step("done", "gate-linux holds 4 Linux wheels"),
        "gate-nvidia": _step("failed", "gate-nvidia: red: the fast checks on this GPU: checks: 31 passed: 30 failed: 1 | "
                             "KEPT from this job", kind="test", tag=tag,
                             parts=dict(columns=["cuda", "ptx"], smoke=True, linked=True, fast=True, fast_carry=False)),
        "gate-amd": _step("done", "green (capi-gate-amd-1)", tag="capi-gate-amd-1"),
        "build-macos": _step("owed", "the Apple build of dddddddddddd is running (pid 7): building metal fast"),
    }
    r.state["carry"] = {
        "column:cuda": dict(tag=tag, gpu=GPU, commit=COMMIT), "column:ptx": dict(tag=tag, gpu=GPU, commit=COMMIT),
        "smoke:nvidia": dict(tag=tag, gpu=GPU, commit=COMMIT), "linked:nvidia": dict(tag=tag, gpu=GPU, commit=COMMIT),
        "fastrows:nvidia": dict(tag=tag, gpu=GPU, commit=COMMIT, passed=30, rows=31)}
    lines = ST.lines(r)
    assert lines[0] == "Mojolearn 0.9.2: frozen at dddddddddddd, freeze number 1 of this version"
    for part in ("identical verify, cuda", "identical verify, ptx", "installed wheel smoke", "linked languages"):
        assert " PASSED " in _row(lines, "NVIDIA", part) and "ran in this freeze (job %s)" % tag in _row(lines, "NVIDIA", part)
    fast = _row(lines, "NVIDIA", "fast checks")
    assert " FAILED " in fast and "30 of 31 passed; the 30 that passed are kept and are not run again" in fast
    assert "[test]" in _row(lines, "NVIDIA", "the gate step")
    assert " PASSED " in _row(lines, "AMD", "identical verify, hip") and " PASSED " in _row(lines, "AMD", "fast checks")
    assert " RUNNING " in _row(lines, "APPLE", "build (this Mac)")
    assert " WAITING " in _row(lines, "ALL", "one verification") or " NOT STARTED " in _row(lines, "ALL", "one verification")
    assert " NOT ASKED " in _row(lines, "PUBLISH", "PyPI")
    now = [ln for ln in lines if ln.startswith("NOW: ")][0]
    assert now.startswith("NOW: NVIDIA, fast checks: FAILED.")
    # (lane w507) the device table is a part of each gate, shown from the start; no note of a step nobody runs
    assert " PASSED " in _row(lines, "AMD", "device column's checks")
    assert not any("the publish gate also needs the release checks on each GPU" in ln for ln in lines)
    # a job that stopped at its downloads: the parts it never reached are NOT RUN, not failed
    r.state["steps"]["gate-nvidia"]["line"] = "gate-nvidia: red: the downloads: FAILED x.whl"
    r.state["carry"] = {}
    lines = ST.lines(r)
    assert " FAILED " in _row(lines, "NVIDIA", "installed wheel smoke") and " NOT RUN " in _row(lines, "NVIDIA", "fast checks")
    assert " NOT RUN " in _row(lines, "NVIDIA", "linked languages")


def test_the_next_freeze_reads_as_carried_and_one_part_running(tmp_path, monkeypatch):
    r = _release(tmp_path, monkeypatch)
    r.state["freezes"] = [dict(commit=OLD)]
    seed = dict(commit=OLD, tag="nvc-release-gate-1", gpu=GPU, passed=30, rows=31, key="k")
    r.state["steps"] = {
        "stage-linux": _step("done", "staged"),
        "gate-nvidia": _step("owed", "submitted (runs: fast; carried: ...); rerun the release to read it", tag="nvc-release-gate-2",
                             parts=dict(columns=[], smoke=False, linked=False, fast=True, fast_carry=True, fast_seed=seed))}
    r.state["carry"] = {"column:cuda": dict(tag="nvc-release-gate-1", gpu=GPU, commit=OLD),
                        "column:ptx": dict(tag="nvc-release-gate-1", gpu=GPU, commit=OLD),
                        "smoke:nvidia": dict(tag="nvc-release-gate-1", gpu=GPU, commit=OLD),
                        "linked:nvidia": dict(tag="nvc-release-gate-1", gpu=GPU, commit=OLD)}
    lines = ST.lines(r)
    assert "freeze number 2 of this version" in lines[0]
    for part in ("identical verify, cuda", "identical verify, ptx", "installed wheel smoke", "linked languages"):
        row = _row(lines, "NVIDIA", part)
        assert " CARRIED " in row and "from the freeze at cccccccccccc (job nvc-release-gate-1, NVIDIA L40S, 550.54)" in row
    fast = _row(lines, "NVIDIA", "fast checks")
    assert " RUNNING " in fast and "offered the 30 rows that passed from the freeze at cccccccccccc" in fast
    # (lane w507) a job that was not asked for the device table: its table of this commit is in the evidence table
    assert " PASSED " in _row(lines, "NVIDIA", "device column's checks")
    assert "each is carried only at its own unchanged key, the others run" in fast
    assert any(ln.startswith("EARLIER FREEZES of 0.9.2: cccccccccccc") for ln in lines)


def test_the_machines_are_the_box_tools_own_records(tmp_path, monkeypatch):
    monkeypatch.delenv("MOJOLEARN_DEVPOD_STATE", raising=False)
    monkeypatch.delenv("MOJOLEARN_STEWARD_DO_STATE", raising=False)
    assert ST.machines(tmp_path) == ["none is up, by the box tools' own records"]
    pod = tmp_path / "devpods" / "nvc1"
    pod.mkdir(parents=True)
    (pod / "state.env").write_text("POD_ID=abc123\nGPU='NVIDIA L40S'\nCOST_HR=0.86\n")
    (tmp_path / "devpods" / "old.down-20261001T000000Z").mkdir()
    amd = tmp_path / "do-amd-steward"
    amd.mkdir()
    (amd / "state.env").write_text("DROPLET_ID=9\nSIZE=gpu-mi300x1-192gb\nPRICE=1.99\nCREATED=2026-12-18T15:00:00Z\n")
    assert ST.machines(tmp_path) == [
        "nvc1: up and billing (NVIDIA L40S, $0.86 an hour, id abc123)",
        "the AMD droplet: up and billing (gpu-mi300x1-192gb, $1.99 an hour, since 2026-12-18T15:00:00Z)"]
    store = tmp_path / "unit-store-apple"
    store.mkdir()
    (store / "REBUILT.tsv").write_text(
        "t\tk1\tmetal\tidentical\tmojolearn_core_metal_identical\tdiffer\t133\t9219064\tmac\tmac\n"
        "t\tk2\tmetal\tidentical\tunit_cluster\tsame\t0\t100\tmac\tmac\n")
    assert ST.rebuilt_alarms(tmp_path) == [
        "unit-store-apple: 2 libraries built again for a stored key, 1 came out as other bytes (last: metal identical "
        "mojolearn_core_metal_identical, 133 of 9219064 bytes, on mac)"]


def test_a_finished_step_adds_to_the_record_and_the_plan_prices_what_is_left(tmp_path, monkeypatch):
    r = _release(tmp_path, monkeypatch)
    ev = tmp_path / "evidence"
    assert ST.estimates(ev)["build-macos"][0] == 6913 and "gate-nvidia" not in ST.estimates(ev)   # the 0.9.1 numbers
    for began, at in (("2026-12-18T10:00:00Z", "2026-12-18T10:20:00Z"), ("2026-12-18T12:00:00Z", "2026-12-18T12:10:00Z"),
                      ("2026-12-18T14:00:00Z", "2026-12-18T14:30:00Z")):
        ST.note_timing(ev, VERSION, COMMIT, "gate-nvidia", dict(status="done", line="green (t)", began=began, at=at))
    # a carried gate and a skipped step took no machine time: they are not recorded
    ST.note_timing(ev, VERSION, COMMIT, "gate-amd", dict(status="done", line="carried, no box job: x", began="2026-12-18T10:00:00Z",
                                                         at="2026-12-18T10:00:01Z"))
    ST.note_timing(ev, VERSION, COMMIT, "crates", dict(status="done", line="skipped (no --crates)", began="2026-12-18T10:00:00Z",
                                                       at="2026-12-18T10:00:01Z"))
    assert ST.estimates(ev)["gate-nvidia"] == (1200, "median of the last 3 recorded") and "gate-amd" not in ST.estimates(ev)
    r.state["steps"] = {s: _step("done", "x") for s in RC.STEPS if s not in ("gate-nvidia", "build-macos", "admit")}
    lines = ST.cost_lines(r)
    text = "\n".join(lines)
    assert "gate-nvidia       the NVIDIA pod" in text and "about 20 min (median of the last 3 recorded)" in text
    assert "about 1 h 55 min (0.9.1, every unit compiled" in text
    assert "admit             this Mac" in text and "no record yet: the first run writes it" in text
    # the gate and the Mac build overlap: the wall time counts the longer one once
    assert "overlaps counted once: about 1 h 55 min" in text
    assert "Never an Apple machine" in text and set(ST.MACHINE) == set(RC.STEPS)


def test_the_release_marks_a_kind_and_when_a_step_began_and_retry_keeps_the_carry(tmp_path, monkeypatch):
    r = _release(tmp_path, monkeypatch, status=False, only="freeze-changelog")
    r.state["commit"] = None
    noted = []
    monkeypatch.setattr(RC.STATUS, "note_timing", lambda *a, **k: noted.append(a[3]))
    monkeypatch.setattr(RC.Release, "step_freeze_changelog",
                        lambda self: (_ for _ in ()).throw(RC.Failed("the box did not answer: ssh rc 255")))
    assert r.go() == 1
    rec = r.state["steps"]["freeze-changelog"]
    assert rec["status"] == "failed" and rec["kind"] == "infrastructure" and rec["began"]
    began = rec["began"]
    monkeypatch.setattr(RC.Release, "step_freeze_changelog", lambda self: "CHANGELOG.md has ## 0.9.2")
    assert r.go() == 0
    rec = r.state["steps"]["freeze-changelog"]
    assert rec["status"] == "done" and rec["began"] == began and "kind" not in rec and noted == ["freeze-changelog"]
    # --retry drops the step's record and leaves THE CARRY; --redo also carries nothing for the step
    r.state["carry"] = {"column:cuda": dict(key="k", version=VERSION, commit=OLD, gpu=GPU)}
    r.args.retry, r.args.only = "gate-nvidia", "gate-nvidia"
    r.state["steps"]["gate-nvidia"] = _step("failed", "x", tag="t1")
    seen = []
    monkeypatch.setattr(RC.Release, "step_gate_nvidia",
                        lambda self: seen.append((dict(self.state["steps"].get("gate-nvidia") or {}), self.redo_steps)) or "green")
    r.state["commit"] = COMMIT
    monkeypatch.setattr(RC.Release, "ensure_tree", lambda self: None)
    assert r.go() == 0 and seen == [({}, set())] and "column:cuda" in r.state["carry"]
    # --status prints and changes nothing
    r.args.status, before = True, dict(r.state["steps"])
    assert r.go() == 0 and r.state["steps"] == before


def test_the_tail_packs_the_state_and_the_records_small_files_never_the_wheels(tmp_path, monkeypatch):
    """(lane w506; tools/release_tool/tail.py) What a runner needs to finish a release is the state and the small
    files the record is made of, under the evidence root's own paths; the wheels are taken from the candidate release
    and hashed there (tools/ops/release_tail_restore.sh)."""
    import tarfile
    r = _release(tmp_path, monkeypatch)
    rel = r.rel
    for name, text in (("reports/cpu.json", "{}"), ("records/cpu.record.json.gz", "x"), ("admit.json", "{}"),
                       ("ledger.json", "{}"), ("audit.json", "{}"), ("SHA256SUMS", "s"), ("logs/admit.log", "ok"),
                       ("dist/linux/mojolearn_core-0.9.2-py3-none-manylinux_2_28_x86_64.whl", "wheel"),
                       ("native/linux/mojolearn-core-0.9.2-linux-x86_64.tar.gz", "archive")):
        (rel / name).parent.mkdir(parents=True, exist_ok=True)
        (rel / name).write_text(text)
    r.state["manifest_sha256"] = "a" * 64
    r.save()
    archive, digest = r.tail_pack()
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    home = "release/%s" % VERSION
    for want in ("capi-state.json", "%s/reports/cpu.json" % COMMIT[:12], "%s/admit.json" % COMMIT[:12],
                 "%s/logs/admit.log" % COMMIT[:12], "%s/SHA256SUMS" % COMMIT[:12]):
        assert "%s/%s" % (home, want) in names, want
    assert not any(n.endswith((".whl", ".tar.gz")) for n in names)
    assert not any(n.startswith("/") or ".." in n.split("/") for n in names)
    assert digest == RC.sha256(archive) and r.tail_tag == "release-state-%s-%s" % (VERSION, COMMIT[:12])


def test_a_tail_stage_is_the_tools_own_step_and_an_owed_stage_is_not_green(tmp_path, monkeypatch):
    import pytest
    r = _release(tmp_path, monkeypatch, status=False, publish="pypi")
    monkeypatch.setattr(RC.STATUS, "note_timing", lambda *a, **k: None)
    with pytest.raises(RC.Failed, match="no sealed freeze"):
        r.tail_stage("record")
    r.state["manifest_sha256"] = "a" * 64
    with pytest.raises(RC.Failed, match="no stage"):
        r.tail_stage("homebrew")                                        # a channel's job, not a stage of the tool
    sent = []
    monkeypatch.setattr(RC.Release, "publish_upload",
                        lambda self, target: sent.append(target) or "published to pypi (run 7)")
    assert r.tail_stage("pypi") == 0 and sent == ["pypi"]
    assert r.done("publish") and r.state["steps"]["publish"]["publish"] == "pypi"
    assert r.tail_stage("pypi") == 0 and sent == ["pypi"]              # recorded: never uploaded twice
    monkeypatch.setattr(RC.Release, "ensure_tree", lambda self: None)
    monkeypatch.setattr(RC.Release, "step_published",
                        lambda self: (_ for _ in ()).throw(RC.Owed("the published check is running")))
    assert r.tail_stage("published") == 1 and not r.done("published")   # owed on a runner is a red job
    monkeypatch.setattr(RC.Release, "step_published", lambda self: "published check passed (run 8)")
    assert r.tail_stage("published") == 0 and r.done("published")
    assert r.state["steps"]["published"]["publish"] == "pypi"
    # the workflow runs the stages in the tool's order and each job starts from the frozen files
    text = (ROOT / ".github" / "workflows" / "release-tail.yml").read_text()
    order = [text.index("\n  %s:\n" % job) for job in ("pypi", "published", "crates", "record", "homebrew", "julia")]
    # (the Julia and R jobs read the release's tag, which carries the records commit: they restore nothing)
    assert order == sorted(order) and text.count("bash tools/ops/release_tail_restore.sh") == 5
    for job in ("julia_install", "r_package", "cran"):
        assert "\n  %s:\n" % job in text, job
    # (2026-12-19) no channel needs a secret someone must make: the tap's job pushes only when HOMEBREW_TAP_TOKEN
    # exists and ends green without it (the release machine pushes the tap with its own login); R-universe has no
    # job and no secret (its registry names one branch of this repository, which the release moves)
    tap = text[text.index("\n  homebrew:\n"):text.index("\n  julia_install:\n")]
    assert tap.index('if [ -z "${TAP_TOKEN:-}" ]') < tap.index('echo "have=false"') < tap.index("release_tail_restore.sh")
    assert tap.count("if: steps.secret.outputs.have == 'true'") == 2 and "exit 1" not in tap.split("- name: The release")[0]
    assert "\n  r_universe:\n" not in text and "R_UNIVERSE_TOKEN" not in text + RC.source()
    assert "HOMEBREW_TAP_TOKEN" not in RC.SECRET_OF.values() and sorted(RC.MACHINE_CHANNELS) == ["homebrew"]
    assert {ln.split("secrets.")[1].split(" ")[0] for ln in text.splitlines() if "${{ secrets." in ln} == {
        "CARGO_REGISTRY_TOKEN", "HOMEBREW_TAP_TOKEN"}
    # the website is not part of a release (Andrew, 2026-12-19), and the tail runs from the channel ref, by the seal
    assert "\n  site:\n" not in text and "publish_sites" not in text
    assert 'test "$GITHUB_REF"' not in text and "SEAL_SHA256: ${{ inputs.seal_sha256 }}" in text
    assert tuple(RC.TAIL_STAGES) == ("pypi", "published", "crates", "record")
    assert "pull_request" not in text.split("\non:\n")[1].split("\npermissions:")[0]
    for stage in RC.TAIL_STAGES:
        assert "python3 tools/release_capi.py tail %s --version" % stage in text, stage


def test_the_status_says_what_is_being_uploaded_how_fast_and_how_long_is_left():
    """(lane w506) At 0.9.1 the candidate went through the laptop at about 150 KB/s with nothing on the screen. The
    files this Mac sends are counted in megabytes with the speed so far and the time left; the files a GitHub runner
    sends are named as sent off this Mac."""
    assert ST.upload_lines({}) == []
    one = ST.upload_lines({"upload": dict(tag="gate-inputs-0.9.2-dddddddddddd", file="mojolearn-0.9.2-macos.whl",
                                          files=3, files_done=1, bytes=400_000_000, bytes_done=100_000_000,
                                          seconds=200)})
    assert one == ["uploading gate-inputs-0.9.2-dddddddddddd from this Mac: 100 of 400 MB (file 2 of 3: "
                   "mojolearn-0.9.2-macos.whl), 0.5 MB/s, about 10 min left"]
    first = ST.upload_lines({"upload": dict(tag="t", file="a.whl", files=2, files_done=0, bytes=10_000_000,
                                            bytes_done=0, seconds=0)})
    assert "no speed yet" in first[0] and "0 of 10 MB" in first[0]
    remote = ST.upload_lines({"uploads": {"gate-linux-0.9.2-dddddddddddd": dict(
        token="ab12", names=["a.whl", "b.whl"], megabytes=812, at="2026-12-19T18:00:00Z")}})
    assert remote == ["uploading gate-linux-0.9.2-dddddddddddd on a GitHub runner: 2 files, 812 MB, sent off this Mac "
                      "(run-name token ab12, since 2026-12-19T18:00:00Z)"]


def test_the_status_names_the_checks_commit_when_a_retool_moved_it(tmp_path, monkeypatch):
    r = _release(tmp_path, monkeypatch)
    assert r.checks == COMMIT
    assert not any("--retool" in ln for ln in ST.lines(r))
    r.state["checks_commit"] = "e" * 40
    r.state["retools"] = [dict(source=COMMIT, was=COMMIT, to="e" * 40, at="2026-12-19T18:00:00Z")]
    r.state["freeze_manifest"] = dict(sha256="a" * 64, files={"x.whl": "b" * 64}, libraries={})
    lines = ST.lines(r)
    assert r.checks == "e" * 40 and r.commit == COMMIT
    assert lines[1] == ("the shipped bytes are those built from dddddddddddd; the checks, gate scripts and evidence "
                        "table are of eeeeeeeeeeee (--retool, 1 time(s))")
    assert lines[2] == "the freeze as bytes: manifest aaaaaaaaaaaa (1 files a user receives)"
    # the release's directory and its candidate tags are named by the source of the bytes; only the release
    # candidate, sealed with the evidence tables, points at the checks commit
    assert r.rel.name == COMMIT[:12] and r.candidate_tag.endswith(COMMIT[:12])
    assert r.tag_commit(r.gate_tag) == COMMIT and r.tag_commit(r.linux_tag) == COMMIT
    assert r.tag_commit(r.candidate_tag) == "e" * 40


def test_a_retool_is_refused_for_a_path_a_shipped_file_is_built_from(tmp_path, monkeypatch):
    """(lane w506; Andrew, 2026-12-19: "freeze the shipped bytes, not a commit") --retool takes a commit that changes
    check programs, the release tool, gate scripts or documents, and refuses, by name, one that changes anything a
    shipped file is built from, a build key's own file, or the toolbox's workflow."""
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    def commit(files):
        for name, text in files.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
        subprocess.run(g + ["add", "-A"], check=True, capture_output=True)
        subprocess.run(g + ["commit", "-q", "-m", "x"], check=True, capture_output=True)
        return subprocess.run(g + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(RC, "ROOT", repo)
    r = _release(tmp_path, monkeypatch)
    c1 = commit({"src/core/a.mojo": "1\n", "tests/native/x_check.mojo": "1\n", "tools/ops/capi_split.py": "1\n",
                 "tools/release_tool/gates.py": "1\n", "docs/a.md": "1\n", "python_capi/mojolearn_capi/a.py": "1\n",
                 ".github/workflows/matlab-toolbox.yml": "1\n", "tools/test_release.py": "1\n"})
    c2 = commit({"tests/native/x_check.mojo": "2\n", "tools/release_tool/gates.py": "2\n", "docs/a.md": "2\n",
                 "tools/test_release.py": "2\n", "tools/ops/capi_gpu_gate_job.sh": "1\n"})
    assert r.retool_refusals(c1, c1, c2) == []
    c3 = commit({"src/core/a.mojo": "2\n"})
    assert r.retool_refusals(c1, c2, c3) == ["src/core/a.mojo is an input of a shipped file"]
    c4 = commit({"src/core/a.mojo": "1\n", "python_capi/mojolearn_capi/a.py": "2\n", "tools/ops/capi_split.py": "2\n",
                 ".github/workflows/matlab-toolbox.yml": "2\n", "tools/new_tool.py": "1\n"})
    assert sorted(r.retool_refusals(c1, c2, c4)) == [
        ".github/workflows/matlab-toolbox.yml builds the MATLAB toolbox from the frozen commit's tag",
        "python_capi/mojolearn_capi/a.py is an input of a shipped file",
        "tools/new_tool.py is an input of a shipped file",
        "tools/ops/capi_split.py is an input of a shipped file"]
    # a commit that is not a descendant of the checks commit is refused whatever it changes
    assert r.retool_refusals(c1, c4, c2) == ["%s does not descend from the checks commit %s" % (c2[:12], c4[:12])]


def test_the_freezes_evidence_table_is_kept_beside_the_state_and_put_back(tmp_path, monkeypatch):
    """(lane w506) At 0.9.1 admit refused because the release worktree's docs/tests/latest held an older commit's
    table (a `git checkout -- docs/tests/latest` there). The freeze's table is kept outside every git worktree after
    each step and put back before a step when the tree's is no longer this freeze's."""
    r = _release(tmp_path, monkeypatch)
    VT = RC.VT
    tree = r.tree_path
    r.state["tree_commit"] = COMMIT
    rows = {("native", "a_check"): dict(kind="native", name="a_check", verdict="passed", key="k" * 64, ran_sha=COMMIT,
                                        ran_date="2026-12-19", job="cpc1-1", seconds="1", log="logs/native/a.log",
                                        detail="x")}
    VT.write_table(tree / RC.LATEST_DIR, rows, sha=COMMIT, tier="release")
    (tree / RC.LATEST_DIR / "logs" / "native").mkdir(parents=True)
    (tree / RC.LATEST_DIR / "logs" / "native" / "a.log").write_text("ok\n")
    assert r.table_sha(tree / RC.LATEST_DIR) == COMMIT and r.table_keep() is True
    assert r.table_sha(r.table_kept) == COMMIT and (r.table_kept / "logs" / "native" / "a.log").read_text() == "ok\n"
    assert r.table_restore() is False                                   # the tree's table is this freeze's: untouched
    VT.write_table(tree / RC.LATEST_DIR, rows, sha=OLD, tier="release")   # an older commit's table put over it
    assert r.table_keep() is False                                      # never kept: it is not this freeze's
    assert r.table_restore() is True and r.table_sha(tree / RC.LATEST_DIR) == COMMIT
    import shutil
    shutil.rmtree(tree / RC.LATEST_DIR)                                 # or the table gone altogether
    assert r.table_restore() is True and r.table_sha(tree / RC.LATEST_DIR) == COMMIT
    # a --retool keeps its own table: the kept one is per checks commit
    r.state["checks_commit"] = "e" * 40
    assert r.table_kept.name == "e" * 12 and r.table_restore() is False
