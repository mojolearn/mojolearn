# SPDX-License-Identifier: Apache-2.0
"""Columns recorded in STAGES, one recorder run per release family, never lost (record-stages-1; Andrew 2026-12-01:
"why can't the apple be done in stages? keep progress from being lost?"; "the verification should work that way for
EVERYTHING"). A stage interrupted mid-way leaves the others taken and resumes itself; a changed family invalidates
only its stage; the union is refused while a stage is missing; the disk floor refuses; the box job's finished stages
are kept whatever its exit; the CPU workflow runs one part per stage. Fakes only: no recorder, no box, no GitHub."""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import release  # noqa: E402
import release_content_key as K  # noqa: E402
from test_release_content_key import FAM, HEAD, LANES, released, wheel  # noqa: E402

MACOS = "mojolearn-0.9.0-py3-none-macosx_26_0_arm64.whl"


def arg(cmd, name):
    return cmd[cmd.index(name) + 1]


def fake_recorder(column="apple", fail=(), seen=None):
    """A runner standing in for tools/identity_wheel_record.py: it writes the stage's summary and one complete record
    per call, or, for a stage whose lanes include one in FAIL, a complete:false checkpoint and exit 1 (interrupted)."""
    def run(cmd, env, log, detach=False):
        cmd = [str(c) for c in cmd]
        if "--record-families" not in cmd:
            return 0
        out = pathlib.Path(arg(cmd, "--out"))
        lanes = [t[len("lane."):] for t in arg(cmd, "--record-families").split(",")]
        if seen is not None:
            seen.append(dict(lanes=lanes, workers=arg(cmd, "--workers-per-gpu") if "--workers-per-gpu" in cmd else None,
                             venv=arg(cmd, "--venv") if "--venv" in cmd else None,
                             chunks=(env or {}).get("MOJOLEARN_RECORD_CHUNKS_PER_WORKER")))
        w = out / ("%s-m4" % column if column == "apple" else column) / "w0"
        w.mkdir(parents=True, exist_ok=True)
        broken = bool(set(lanes) & set(fail))
        (w / "x.lanes-1.identical.json").write_text(json.dumps(dict(complete=not broken, cells={l: 1 for l in lanes})))
        if broken:
            return 1
        (out / "identity-wheels.json").write_text(json.dumps(dict(
            schema="mojolearn.identity-wheels.v1", ok=True, columns={column: dict(
                owed=len(lanes), rc=0, chunks=[dict(worker=0, lanes=len(lanes), records=[dict(admissible=True)])])})))
        return 0
    return run


def staged(tmp_path, runner, column="apple", **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    w = wheel(tmp_path / MACOS, **kw)
    r = released(tmp_path, w)
    r.runner = runner
    r.smoke_python = lambda: "python3"
    r.label_device = lambda vendor: "m4"
    return r, w


# ---------------------------------------------------------------- the cut
def test_every_lane_is_in_exactly_one_stage_smallest_first():
    stages = K.stages(FAM, LANES)
    assert stages == [("linear", ["lin-a"]), ("shared", ["unknown"]), ("trees", ["tree-a", "both"])]
    assert sorted(l for _s, ls in stages for l in ls) == sorted(LANES)
    assert K.stage_of(FAM, "both") == "trees"              # several families: the last in the map's order
    assert K.stage_of(FAM, "not-in-the-map") == "shared"
    assert K.stage_families(FAM, ["both"]) == ["linear", "shared", "trees"]


def test_the_real_map_puts_every_lane_in_one_stage():
    import release_families as RF
    fam = RF.load()
    lanes = sorted(fam.lanes)
    stages = K.stages(fam, lanes)
    assert sum(len(l) for _s, l in stages) == len(lanes) and len({s for s, _l in stages}) == len(stages)
    assert [len(l) for _s, l in stages] == sorted(len(l) for _s, l in stages)


# ---------------------------------------------------------------- the Mac: stages kept at once, never lost
def test_a_stage_interrupted_midway_leaves_the_others_taken_and_resumes(tmp_path):
    seen = []
    r, w = staged(tmp_path, fake_recorder(fail={"tree-a"}, seen=seen))
    with pytest.raises(release.StepFailed) as err:
        r.apple_identity_gate()
    assert "stage(s) failed: trees" in str(err.value) and "owed: apple: trees (2 lanes)" in str(err.value)
    assert [s["lanes"] for s in seen] == [["lin-a"], ["unknown"], ["both", "tree-a"]]   # smallest first
    kept = K.entries(r.advance_store(), "apple")
    assert sorted(e["manifest"]["stage"] for e in kept) == ["linear", "shared"]
    assert all(e["manifest"].get("stage_key") for e in kept)
    trees = r.stage_root("apple") / "trees"
    assert (trees / "stage.json").is_file()                                  # kept for its resume
    assert not (r.stage_root("apple") / "linear").exists()                   # in the store, not twice on disk
    assert r.lanes_owed("apple") == ["tree-a", "both"]
    # THE RERUN: the kept stages are taken, only trees runs, into the same directory, same venv path, same workers
    seen.clear()
    r.runner = fake_recorder(seen=seen)
    r.advance_refresh()
    line = r.apple_identity_gate()
    assert [s["lanes"] for s in seen] == [["both", "tree-a"]]
    assert seen[0]["workers"] == "1" and seen[0]["venv"] == str(r.stage_root("apple") / ".venv")
    assert seen[0]["chunks"] == "1"                     # the stage's K, passed to the source recorder explicitly
    assert "RESUMED with 1 worker(s)" in "\n".join(r.lines)
    assert line.startswith("apple column: the union of 3 stored record(s)")
    assert r.lanes_owed("apple") == []


def test_a_torn_or_unfinished_record_is_never_kept(tmp_path):
    r, w = staged(tmp_path, fake_recorder())
    out = tmp_path / "stage"
    (out / "w0").mkdir(parents=True)
    (out / "w0" / "a.identical.json").write_text('{"complete": tr')
    (out / "w0" / "b.identical.json").write_text('{"complete": false}')
    assert sorted(r.stage_records_complete(out)) == ["a.identical.json is unreadable", "b.identical.json is complete:false"]


def test_a_stage_recorded_for_other_lanes_starts_fresh(tmp_path):
    r, w = staged(tmp_path, fake_recorder())
    out = tmp_path / "s"
    out.mkdir()
    (out / "stage.json").write_text(json.dumps(dict(lanes=["x"], wheel_sha256="w")))
    assert r.stage_resume(out, ["y"], "w") is None and not out.exists()
    assert list(tmp_path.glob("s.stale-*"))


def test_a_stage_resumes_with_its_own_workers_and_chunks_per_worker(tmp_path, monkeypatch):
    # box-parallel, 2026-12-02: a K=4 one-worker stage left w0..w3; the chunk count was passed back as 4 workers
    r, w = staged(tmp_path, fake_recorder())
    out = tmp_path / "s"
    for i in range(4):
        (out / "apple-m4" / ("w%d" % i)).mkdir(parents=True)
    (out / "stage.json").write_text(json.dumps(dict(lanes=["x"], wheel_sha256="w", workers=None, chunks_per_worker=4)))
    monkeypatch.setenv(r.CHUNKS_ENV, "2")                 # this shell's K never changes a started stage
    assert r.stage_chunks(out) == 4 and r.stage_resume(out, ["x"], "w") == 1
    (out / "stage.json").write_text(json.dumps(dict(lanes=["x"], wheel_sha256="w", workers=2, chunks_per_worker=4)))
    assert r.stage_resume(out, ["x"], "w") == 2           # the count the stage was started with
    (out / "stage.json").write_text(json.dumps(dict(lanes=["x"], wheel_sha256="w", workers=None)))
    assert r.stage_chunks(out) == 2 and r.stage_resume(out, ["x"], "w") == 2   # older tooling: this run's K


def test_chunks_per_worker_is_refused_for_a_source_recorder_that_predates_it(tmp_path, monkeypatch):
    r, w = staged(tmp_path, fake_recorder())
    r.recorder_supports = lambda flag: flag != r.CHUNKS_ENV
    monkeypatch.setenv(r.CHUNKS_ENV, "3")
    with pytest.raises(release.StepFailed) as err:
        r.apple_identity_gate()
    assert "MOJOLEARN_RECORD_CHUNKS_PER_WORKER=3 asked, but the source recorder" in str(err.value)
    assert json.loads((r.stage_root("apple") / "linear" / "stage.json").read_text())["chunks_per_worker"] == 3


def test_a_changed_family_invalidates_only_its_stage(tmp_path):
    r, w = staged(tmp_path, fake_recorder())
    r.apple_identity_gate()
    assert len(K.entries(r.advance_store(), "apple")) == 3
    # the release's wheel: the linear unit moved. Only the lanes that load linear record again: lin-a (its stage),
    # `both` (in the trees stage, it loads linear too) and the lane of unknown loads (it reads every bucket)
    (tmp_path / "new").mkdir()
    (tmp_path / "trees").mkdir()
    w2 = wheel(tmp_path / "new" / MACOS, linear=b"LIN2")
    r2 = released(tmp_path / "r2", w2)
    r2.advance_store = lambda: r.advance_store()
    assert r2.lanes_owed("apple") == ["lin-a", "both", "unknown"]
    assert [s for s, _l in r2.record_stages("apple")] == ["linear", "shared", "trees"]
    w3 = wheel(tmp_path / "trees" / MACOS, trees=b"TREES2")
    r3 = released(tmp_path / "r3", w3)
    r3.advance_store = lambda: r.advance_store()
    assert r3.lanes_owed("apple") == ["tree-a", "both", "unknown"] and "linear" not in dict(r3.record_stages("apple"))


def test_families_records_only_the_chosen_stages_and_names_the_rest(tmp_path):
    seen = []
    r, w = staged(tmp_path, fake_recorder(seen=seen))
    r.args.families = "trees"
    with pytest.raises(release.StepFailed, match=r"owed: apple: linear \(1 lane\), shared \(1 lane\) \(not chosen"):
        r.apple_identity_gate()
    assert [s["lanes"] for s in seen] == [["both", "tree-a"]]
    r.args.families = "nope"
    with pytest.raises(SystemExit, match="unknown famil"):
        r.chosen_stages()


def test_the_disk_floor_refuses_before_any_stage(tmp_path, monkeypatch):
    seen = []
    r, w = staged(tmp_path, fake_recorder(seen=seen))
    monkeypatch.setenv("MOJOLEARN_RECORD_DISK_FLOOR_GIB", "1e9")
    with pytest.raises(release.StepFailed, match="not started: .* GiB free .* below the floor"):
        r.apple_identity_gate()
    assert seen == [] and "GiB free on" in "\n".join(r.lines)
    monkeypatch.delenv("MOJOLEARN_RECORD_DISK_FLOOR_GIB")
    assert r.disk_floor_gib() == r.STAGE_DISK_FLOOR_GIB == 5.0


def test_the_laptop_cpu_column_records_in_stages_too(tmp_path):
    seen = []
    r, w = staged(tmp_path, fake_recorder(column="cpu", seen=seen))
    assert r.cpu_laptop_record().startswith("cpu column: the union of 3 stored record(s)")
    assert len(seen) == 3 and sorted(e["manifest"]["stage"] for e in K.entries(r.advance_store(), "cpu")) == [
        "linear", "shared", "trees"]


def test_the_union_is_refused_while_a_stage_is_missing(tmp_path):
    r, w = staged(tmp_path, fake_recorder(fail={"unknown"}))
    with pytest.raises(release.StepFailed):
        r.apple_identity_gate()
    for step in ("gate-nvidia", "gate-amd", "gate-apple", "identity-cpu"):
        r.mark(step)
    with pytest.raises(release.StepFailed, match=r"^owed: apple: shared \(1 lane\): nothing is admitted"):
        r.step_identity_admit()


# ---------------------------------------------------------------- the box job
def test_the_box_job_is_given_its_stages_and_its_finished_stages_are_kept_whatever_its_exit(tmp_path, monkeypatch):
    w = wheel(tmp_path / "core.whl")
    r = released(tmp_path, w)
    monkeypatch.setattr(r, "candidate_gate_wheels", lambda vendor: [w])
    monkeypatch.setattr(r, "units_plan", lambda vendor: None)
    args = r.gate_identity_args("nvidia")
    plan = json.loads(pathlib.Path(arg(args, "--record-stages-file")).read_text())
    assert plan == [["linear", "lane.lin-a"], ["shared", "lane.unknown"], ["trees", "lane.both,lane.tree-a"]]
    # the job died in trees: linear and shared came home finished (rc 0, a proving summary, complete records)
    out = tmp_path / "gate-out"
    for stage, lanes, rc in (("linear", ["lin-a"], 0), ("shared", ["unknown"], 0), ("trees", ["both"], 1)):
        d = out / "identity" / "stages" / stage
        (d / "nvidia-l40s" / "w0").mkdir(parents=True)
        (d / "nvidia-l40s" / "w0" / "r.identical.json").write_text(json.dumps(dict(complete=rc == 0)))
        (d / "stage.json").write_text(json.dumps(dict(stage=stage, lanes=lanes, rc=rc)))
        (d / "identity-wheels.json").write_text(json.dumps(dict(schema="mojolearn.identity-wheels.v1", ok=rc == 0,
            columns={c: dict(owed=len(lanes), rc=rc, chunks=[dict(lanes=len(lanes), records=[dict(admissible=True)])])
                     for c in ("nvidia", "ptx")})))
    assert r.deposit_gate_stages("nvidia", out, tmp_path / "work") == ["linear", "shared"]
    kept = K.entries(r.advance_store(), "gate-nvidia")
    assert all(e["manifest"]["gate_ok"] is False and e["manifest"]["columns"] == ["nvidia", "ptx"] for e in kept)
    assert r.lanes_owed("nvidia") == ["tree-a", "both"] and r.lanes_owed("ptx") == ["tree-a", "both"]
    assert not r.take_gate("nvidia", tmp_path / "taken")                  # identity only: the device checks run


def test_the_gate_plan_carries_the_stages_and_lane_tokens(tmp_path):
    import release_gate as G
    w = tmp_path / "core.whl"
    w.write_bytes(b"x")
    plan = G.Plan("nvidia", "0.9.0", "a" * 40, "/t", tmp_path / "out", [w], "tag1", identity_columns=["nvidia"],
                  label_device="l40s", record_families="lane.lin-a,lane.both,shared._mojolearn",
                  record_stages=[["linear", "lane.lin-a"], ["trees", "lane.both,lane.tree-a"]])
    text = plan.env_text()
    assert "GATE_RECORD_STAGES=(linear=lane.lin-a trees=lane.both,lane.tree-a)" in text
    assert "GATE_STAGE_DISK_FLOOR_GB=5" in text
    with pytest.raises(SystemExit, match="bad stage"):
        G.Plan("nvidia", "0.9.0", "a" * 40, "/t", tmp_path / "out", [w], "tag1", identity_columns=["nvidia"],
               label_device="l40s", record_stages=[["trees", "all"]])


def test_the_box_job_script_records_stage_by_stage_and_sends_each_home():
    text = (ROOT / "tools" / "ops" / "release_gate_job.sh").read_text()
    assert subprocess.run(["bash", "-n", str(ROOT / "tools" / "ops" / "release_gate_job.sh")]).returncode == 0
    assert 'for ent in "${GATE_RECORD_STAGES[@]}"' in text and '--snapshot "$json" "$RES" periodic' in text
    assert 'out/identity/stages/$sname' in text or '$GATE_WORK/out/identity/stages/$sname' in text


# ---------------------------------------------------------------- GitHub: one matrix part per stage
def test_the_cpu_workflow_runs_one_part_per_stage():
    import yaml
    doc = yaml.safe_load((ROOT / ".github" / "workflows" / "cpu-identity-gate.yml").read_text())
    run = doc["jobs"]["wheel-plan"]["steps"][0]["run"]
    py = run.split("<<'PYPLAN'\n", 1)[1].split("PYPLAN", 1)[0]

    def parts(spec, shards="4"):
        p = subprocess.run([sys.executable, "-c", py], env=dict(os.environ, PLAN_FAMILIES=spec, SHARDS=shards),
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return json.loads(p.stdout.split("=", 1)[1])
    got = parts("stages:linear*1=lin-a;trees*2=both,tree-a")
    assert [(x["name"], x["shard"]) for x in got] == [("linear-0of1", "0/1"), ("trees-0of2", "0/2"), ("trees-1of2", "1/2")]
    assert got[1]["families"] == "lane.both,lane.tree-a"
    assert [x["name"] for x in parts("all")] == ["0", "1", "2", "3"]
    col = doc["jobs"]["wheel-column"]
    assert "matrix.part.name" in json.dumps(col)


def test_the_cpu_stages_are_cut_no_larger_than_a_runner_took_before(tmp_path):
    r, w = staged(tmp_path, fake_recorder())
    stages = r.cpu_github_stages(list(LANES))
    assert [(s, k) for s, _l, k in stages] == [("linear", 1), ("shared", 1), ("trees", 2)]


# ---------------------------------------------------------------- the extended references of several stages
def test_repeated_captures_of_one_column_must_agree_and_evidence_copies_are_not_captures(tmp_path):
    import admit_extended_references as X
    rep = {"status": "PASS", "cases": [{"status": "PASS"}]}
    for stage in ("linear", "trees"):
        d = tmp_path / stage / "extended-references" / "apple"
        d.mkdir(parents=True)
        (d / "verify-distributed-program.json").write_text(json.dumps(rep))
        e = tmp_path / stage / "evidence" / "apple" / "record" / "extended-references" / "apple"
        e.mkdir(parents=True)
        (e / "verify-distributed-program.json").write_text(json.dumps(rep))
    rows = X.all_captures([tmp_path])
    assert len(rows["verify-distributed-program"]["apple"]) == 2          # the evidence copies left out
    assert X.captures([tmp_path])["verify-distributed-program"]["apple"] == rep


# ---------------------------------------------------------------- the source recorder's stage flags (after 0.9.0)
def test_the_recorder_reuses_a_venv_of_the_same_wheels_and_can_skip_the_extended_captures(tmp_path):
    import identity_wheel_record as R
    w = tmp_path / "w.whl"
    w.write_bytes(b"w")
    argv = ["--columns", "cpu", "--wheel", str(w), "--sha256", "w.whl=" + R.sha256(str(w)), "--out",
            str(tmp_path / "o"), "--venv", str(tmp_path / "venv"), "--reuse-venv", "--extended", "no"]
    (tmp_path / "o").mkdir()
    calls = []
    a = R.parse(argv)
    assert a.extended == "no" and a.reuse_venv and R.parse(argv[:-3]).extended == "yes"
    R.Run(a, run=lambda cmd, **kw: calls.append(list(cmd))).install()
    assert len([c for c in calls if c[1:3] == ["-m", "pip"]]) == 2           # the first stage installs
    (tmp_path / "venv" / "bin").mkdir(parents=True)
    (tmp_path / "venv" / "bin" / "python").write_text("")
    calls.clear()
    R.Run(R.parse(argv), run=lambda cmd, **kw: calls.append(list(cmd))).install()
    assert calls == []                                                        # the next stages reuse it
    (tmp_path / "w.whl").write_bytes(b"other")
    calls.clear()
    R.Run(R.parse(argv[:5] + ["w.whl=" + R.sha256(str(w))] + argv[6:]), run=lambda cmd, **kw: calls.append(list(cmd))).install()
    assert len([c for c in calls if c[1:3] == ["-m", "pip"]]) == 2           # other bytes: installed again


def test_the_mac_passes_the_stage_flags_only_to_a_recorder_that_has_them(tmp_path, monkeypatch):
    seen = []
    r, w = staged(tmp_path, fake_recorder(seen=seen))
    calls = []
    inner = r.runner
    r.runner = lambda cmd, env, log, detach=False: (calls.append([str(c) for c in cmd]), inner(cmd, env, log))[1]
    monkeypatch.setattr(r, "recorder_supports", lambda flag: True)
    r.apple_identity_gate()
    assert ["--extended" in c for c in calls] == [False, True, True]          # the first stage captures
    assert all("--reuse-venv" in c for c in calls)
    r0, _ = staged(tmp_path / "old", fake_recorder())
    monkeypatch.setattr(r0, "source_recorder", lambda: str(tmp_path / "missing.py"))
    assert not r0.recorder_supports("--extended")
