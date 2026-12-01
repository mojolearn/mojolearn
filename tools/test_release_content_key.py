# SPDX-License-Identifier: Apache-2.0
"""tools/release_content_key.py and its use in tools/release.py (AGENTS.md part 4, Andrew 2026-12-01: every check runs
once per content): the key does not move across a freeze-only change, a changed unit re-records only its family's
lanes, a record made in advance is taken by the release, and box-stock asks only for what is owed. Fakes only: no
box, no GitHub, no lane."""
import glob
import json
import pathlib
import subprocess
import sys
import zipfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bincache  # noqa: E402
import release  # noqa: E402
import release_content_key as K  # noqa: E402
import release_families as RF  # noqa: E402
from test_release_identity_wheels import make  # noqa: E402

HEAD = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                      check=True).stdout.strip()

FAM = RF.Families(dict(
    schema=RF.SCHEMA,
    families={"shared": ["_mojolearn"], "linear": ["_mojolearn_linear", "_mojolearn_ridge"], "trees": ["_mojolearn_trees"]},
    lanes={"lin-a": "linear", "tree-a": "trees", "both": ["linear", "trees"], "unknown": "shared"},
    python=dict(root="python/mojolearn", rules=[["linear_*.py", "linear"], ["trees_*.py", "trees"],
                                                 ["_verify*.py", "-"], ["*", "shared"]])))
LANES = ["lin-a", "tree-a", "both", "unknown"]


def wheel(path, version="0.9.1.dev0+abc", commit="a" * 40, linear=b"LIN", trees=b"TREES", libs=b"RT", table=b"{}"):
    """A fake core wheel: what the freeze writes (version, commit, table, metadata, the PTX manifest's source
    commit) and what the lanes load (merged natives of two families, a runtime library, Python glue)."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mojolearn/_version.py", '__version__ = "%s"\n' % version)
        z.writestr("mojolearn/identity_columns/COMMIT", commit + "\n")
        z.writestr("mojolearn/verify_reference/table.json", table)
        z.writestr("mojolearn/verify_reference/extended/graph.json", json.dumps(dict(admitted=False, at=commit)))
        z.writestr("mojolearn_core-%s.dist-info/METADATA" % version, "Version: %s\n" % version)
        z.writestr("mojolearn_core-%s.dist-info/RECORD" % version, "x,sha256=%s\n" % commit)
        z.writestr("mojolearn/cuda_ptx/sm_80/PTX_BASELINE.json",
                   json.dumps(dict(files=[dict(file="_mojolearn_native.so", sha256="f" * 64)], source_commit=commit)))
        z.writestr("mojolearn/host/_mojolearn_merged.json", json.dumps(dict(format=1, files={
            "_mojolearn_native_linear_host.so": ["_mojolearn_linear", "_mojolearn_ridge"],
            "_mojolearn_native_trees_host.so": ["_mojolearn_trees"]})))
        z.writestr("mojolearn/host/_mojolearn_native_linear_host.so", linear)
        z.writestr("mojolearn/host/_mojolearn_native_trees_host.so", trees)
        z.writestr("mojolearn/.libs/libMojolearnMath.so", libs)
        z.writestr("mojolearn/linear_glue.py", "def fit(): pass\n")
        z.writestr("mojolearn/trees_glue.py", "def fit(): pass\n")
    return path


def key(tmp_path, name, column="cpu", **kw):
    return K.column_key(column, [wheel(tmp_path / name, **kw)], HEAD, ROOT, FAM)


# ---------------------------------------------------------------- the key
def test_a_freeze_only_change_keeps_the_key(tmp_path):
    # the measurement build's wheels (local version, its commit) against the release's (0.9.0, the freeze commit,
    # another table, other metadata): the same compiled units, the same harness, the same key
    a = key(tmp_path, "a.whl")
    b = key(tmp_path, "b.whl", version="0.9.0", commit="b" * 40, table=b'{"admitted": 1}')
    assert a["digest"] == b["digest"]
    assert "mojolearn/_version.py" not in a["members"] and not [m for m in a["members"] if ".dist-info/" in m]
    assert "mojolearn/cuda_ptx/sm_80/PTX_BASELINE.json" in a["members"]       # keyed, without its source commit
    assert K.covered(a, b, LANES, FAM) == (LANES, {})


def test_a_changed_unit_rerecords_only_its_family(tmp_path):
    a = key(tmp_path, "a.whl")
    b = key(tmp_path, "b.whl", commit="b" * 40, linear=b"LIN2")
    assert a["digest"] != b["digest"]
    ok, why = K.covered(a, b, LANES, FAM)
    assert ok == ["tree-a"]                                   # trees and shared unchanged
    assert set(why) == {"lin-a", "both", "unknown"}           # its family, a lane of both, a lane of unknown loads
    assert "mojolearn/host/_mojolearn_native_linear_host.so" in why["lin-a"] and "linear changed" in why["lin-a"]


def test_a_changed_shared_member_or_harness_rerecords_every_lane(tmp_path):
    a = key(tmp_path, "a.whl")
    b = key(tmp_path, "b.whl", libs=b"RT2")
    assert K.covered(a, b, LANES, FAM)[0] == []
    c = dict(a, harness=dict(a["harness"], **{"tools/identity_break.py": "0" * 40}))
    c["harness_digest"] = K.digest(c["harness"])
    c["digest"] = K.digest(dict(column="cpu", members=c["members"], harness=c["harness"]))
    ok, why = K.covered(a, c, LANES, FAM)
    assert ok == [] and "the harness changed: tools/identity_break.py" in why["tree-a"]
    assert K.covered(a, key(tmp_path, "d.whl", column="apple"), LANES, FAM)[0] == []   # another device class


def test_the_store_takes_the_union_of_its_entries_newest_first(tmp_path):
    store = tmp_path / "store"
    src = tmp_path / "rec"
    (src / "cpu" / "w0").mkdir(parents=True)
    (src / "cpu" / "w0" / "cpu.identical.json").write_text("{}")
    old = key(tmp_path, "old.whl", linear=b"OLD")
    new = key(tmp_path, "new.whl")
    e1 = K.deposit(store, "cpu", old, src, LANES)                       # every lane, at older linear bytes
    e2 = K.deposit(store, "cpu", new, src, ["lin-a", "both"])           # the release re-recorded linear's lanes
    assert K.deposit(store, "cpu", new, src, ["lin-a"]) == e2           # nothing kept twice
    taken, why = K.cover(store, "cpu", [new], LANES, FAM)
    assert [(e["path"], sorted(l)) for e, l in taken] == [(e2, ["both", "lin-a"]), (e1, ["tree-a"])]
    assert list(why) == ["unknown"]                                     # loads unknown: linear moved under it
    assert K.cover(store, "cpu", [new], LANES, FAM, accept=lambda m: False) == ([], {l: "no stored cpu record holds it"
                                                                                     for l in LANES})
    assert K.presumed(store, "cpu", HEAD)["path"] in (e1, e2)


def test_the_freeze_moves_no_compiled_unit_key():
    # THE PROOF IN CODE: a closure-v2 binding key (tools/bincache.py key_fields_closure) reads the Mojo import
    # closure, pixi.toml, pixi.lock, the generator inputs and the shell/Python files the build script executes. No
    # file the freeze writes (release_files, docs_fact_files) is any of them, so the freeze cannot move a key.
    freeze = set(release.release_files()) | set(release.docs_fact_files())
    assert not [f for f in freeze if f.endswith(".mojo") or f.startswith(("pixi.", "bindings/"))]
    assert not [f for f in freeze for d, pin in bincache.GENERATED_SOURCES.values() if f.startswith(d) or f == pin]
    scripts = sorted(glob.glob(str(ROOT / "bindings" / "*.sh")))
    assert len(scripts) > 50
    for script in scripts:
        try:
            files, _ = bincache.executed_inputs(ROOT, script, merged=script.endswith("merged_build.sh"))
        except Exception:
            continue
        assert not freeze & set(files), script


# ---------------------------------------------------------------- the release takes what is recorded
def released(tmp_path, wheel_path):
    r = make(tmp_path, identity_on_wheels=True)
    r.state["commit"] = HEAD
    r.dry = False
    r._family_lanes = (list(LANES), list(LANES), {"x": 1})
    r._advance_fam = FAM
    r.macos_wheel = lambda: wheel_path
    r.split_final = lambda package: wheel_path if package == "linux" else None
    return r


def test_the_release_owes_only_what_no_record_of_the_same_content_holds(tmp_path):
    w = wheel(tmp_path / "mojolearn-0.9.0-py3-none-macosx_26_0_arm64.whl", version="0.9.0", commit="b" * 40)
    r = released(tmp_path, w)
    advance = tmp_path / "advance"
    (advance / "apple" / "w0").mkdir(parents=True)
    (advance / "apple" / "w0" / "apple.identical.json").write_text("{}")
    made = key(tmp_path, "made.whl", column="apple")                  # the measurement build's wheel, recorded early
    K.deposit(r.advance_store(), "apple", made, advance, ["tree-a", "lin-a", "both", "unknown"])
    assert r.lanes_owed("apple") == []
    assert r.record_families("apple") == "none"
    assert r.apple_identity_gate().startswith("Apple column: TAKEN from 1 record(s) of the same content, RUN 0")
    assert [d for d in r.all_record_dirs() if "/taken/apple/" in d]   # the admission reads the taken records
    assert not r.calls                                                # nothing ran


def test_a_partial_record_leaves_exactly_the_changed_lanes_owed(tmp_path):
    w = wheel(tmp_path / "core.whl", linear=b"LIN2")
    r = released(tmp_path, w)
    src = tmp_path / "rec"
    src.mkdir()
    K.deposit(r.advance_store(), "cpu", key(tmp_path, "made.whl"), src, LANES)
    assert r.lanes_owed("cpu") == ["lin-a", "both", "unknown"]
    assert r.record_families("cpu") == "lane.both,lane.lin-a,lane.unknown"
    plan = RF.plan_of_tokens(r.record_families("cpu").split(","), FAM)
    assert RF.lanes_to_record(plan, LANES, FAM) == ["lin-a", "both", "unknown"]   # what the recorder selects


def test_a_stored_box_job_of_the_same_content_is_taken_whole(tmp_path, monkeypatch):
    w = wheel(tmp_path / "core.whl")
    r = released(tmp_path, w)
    monkeypatch.setattr(r, "candidate_gate_wheels", lambda vendor: [w])
    job = tmp_path / "job"
    (job / "identity").mkdir(parents=True)
    (job / "identity" / "identity-wheels.json").write_text("{}")
    store_key = K.column_key("nvidia", [w], HEAD, ROOT, FAM)
    K.deposit(r.advance_store(), "gate-nvidia", store_key, job, LANES, extra=dict(columns=["nvidia", "ptx"], gate_ok=False))
    out = tmp_path / "gate-out"
    assert not r.take_gate("nvidia", out)                     # it did not pass whole: its identity only is taken
    assert r.lanes_owed("ptx") == [] and r.record_families("nvidia") == "none"
    K.deposit(r.advance_store(), "gate-nvidia", dict(store_key, digest="0" * 64), job, LANES,
              extra=dict(columns=["nvidia", "ptx"], gate_ok=True))
    r.__dict__.pop("_advance_cover")
    assert r.take_gate("nvidia", out)
    assert (out / "identity" / "identity-wheels.json").is_file() and (out / "advance.json").is_file()


def test_box_stock_asks_only_for_the_owed_vendor_and_never_stops_the_release(tmp_path, monkeypatch):
    r = released(tmp_path, None)
    r.selected = list(r.STEPS)
    job = tmp_path / "job"
    job.mkdir()
    store_key = dict(key(tmp_path, "made.whl", column="nvidia"))
    K.deposit(r.advance_store(), "gate-nvidia", store_key, job, LANES, extra=dict(columns=["nvidia", "ptx"], gate_ok=True))
    calls = []
    real = subprocess.run

    def stock(cmd, **kw):
        if cmd[0] not in ("nvidia", "amd"):
            return real(cmd, **kw)                              # git ls-tree of the harness
        calls.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 1, "amd: no gpu-mi300x1-192gb or gpu-mi325x1-256gb in any region\n", "")
    monkeypatch.setattr(release.subprocess, "run", stock)
    monkeypatch.setattr(r, "STOCK_CHECKS", {"nvidia": ["nvidia"], "amd": ["amd"]})
    out = r.step_box_stock()                                    # no StepFailed: the release goes on
    assert calls == ["amd"]                                     # NVIDIA is recorded in advance: not asked
    assert "OWED amd: no GPU in stock" in out and "nvidia recorded in advance" in out
    assert list(r.state["stock_owed"]) == ["amd"]


def test_a_vendor_with_no_box_stops_alone_and_the_admit_names_it(tmp_path, monkeypatch):
    r = released(tmp_path, None)
    r.state["box_owed"] = {"amd": dict(why="do_amd_steward.sh up: no stock", at="now")}
    monkeypatch.setattr(r, "candidate_verdict", lambda vendor: (False, "no gate report"))
    monkeypatch.setattr(r, "run_gate", lambda vendor: pytest.fail("no box job without a box"))
    with pytest.raises(release.StepFailed, match="owed: amd: gate-boxes found no box"):
        r.step_gate("amd")
    r.mark("gate-nvidia")
    r.mark("gate-apple")
    r.mark("identity-cpu")
    with pytest.raises(release.StepFailed, match=r"^owed: amd \(gate-amd not passed\)"):
        r.step_identity_admit()


def test_the_mac_records_with_the_recorder_of_the_wheels_source(tmp_path, monkeypatch):
    # record_identity_column.sh takes its tree commit from where it lives and refuses a wheel of another commit: on
    # the Mac the recorder is the SOURCE checkout's (the measurement build's tree), never the tooling checkout's
    w = wheel(tmp_path / "mojolearn-0.9.0-py3-none-macosx_26_0_arm64.whl")
    r = released(tmp_path, w)
    src = tmp_path / "source"
    monkeypatch.setattr(release.Release, "src", property(lambda self: src))
    monkeypatch.setattr(r, "smoke_python", lambda: "python3")
    # (record-stages-1: one recorder run per stage; the fake recorder writes nothing, so every stage stays owed)
    with pytest.raises(release.StepFailed, match=r"stage\(s\) failed: .*no identity-wheels summary"):
        r.apple_identity_gate()
    with pytest.raises(release.StepFailed, match=r"stage\(s\) failed: .*no identity-wheels summary"):
        r.cpu_laptop_record()
    recorders = [c[c.index("--columns") - 1] for c in r.calls if "--columns" in c]
    assert recorders == [str(src / "tools" / "identity_wheel_record.py")] * 6   # 3 stages, two columns
