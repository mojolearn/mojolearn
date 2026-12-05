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
    python=dict(root="bindings/mojolearn", rules=[["linear_*.py", "linear"], ["trees_*.py", "trees"],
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


# ---------------------------------------------------------------- the fast tier (lane content-key-fast-tier)
def gpu_wheel(path, linear=b"LIN", fast=None, ptx=None, flat_fast=None, tokenizer_fast=None):
    """A fake NVIDIA plugin wheel laid out as the release packs it: the identical set under
    `<vendor root>/<arch>/identical/`, the fast set (FAST: its linear bytes; None: an identical-only build) directly in
    the arch directory, the PTX manifest listing both tiers (PTX: its raw bytes instead), and the macOS layout's flat
    fast set (FLAT_FAST) and the fast tokenizer the identical process loads at import (TOKENIZER_FAST)."""
    idx = json.dumps(dict(format=1, files={"_mojolearn_native_linear.so": ["_mojolearn_linear"]}))
    rows = [dict(file="identical/_mojolearn_native_linear.so", numeric_mode="identical", sha256="1" * 64)]
    indexes = [dict(file="identical/_mojolearn_merged.json", sha256="2" * 64)]
    with zipfile.ZipFile(path, "w") as z:
        for d in ("mojolearn/cuda_native/sm_89/", "mojolearn/cuda_ptx/sm_80/", "mojolearn/hip_native/gfx942/"):
            z.writestr(d + "identical/_mojolearn_merged.json", idx)
            z.writestr(d + "identical/_mojolearn_native_linear.so", linear)
            if fast is not None:
                z.writestr(d + "_mojolearn_merged.json", idx)
                z.writestr(d + "_mojolearn_native_linear.so", fast)
        if fast is not None:
            # the fast rows first, as the release's manifest lists them
            rows = [dict(file="_mojolearn_native_linear.so", numeric_mode="fast", sha256=K.sha256_bytes(fast))] + rows
            indexes = [dict(file="_mojolearn_merged.json", sha256="3" * 64)] + indexes
        z.writestr("mojolearn/cuda_ptx/sm_80/PTX_BASELINE.json", ptx if ptx is not None else json.dumps(
            dict(schema="mojolearn.ptx-set.v2", errors=[], files=rows, indexes=indexes, source_commit="c" * 40)))
        if flat_fast is not None:
            z.writestr("mojolearn/_mojolearn_merged.json", idx)
            z.writestr("mojolearn/_mojolearn_native_linear.so", flat_fast)
        if tokenizer_fast is not None:
            z.writestr("mojolearn/_mojolearn_tokenizer_fast.so", tokenizer_fast)
        z.writestr("mojolearn/linear_glue.py", "def fit(): pass\n")
    return path


def gkey(tmp_path, name, column="nvidia", **kw):
    return K.column_key(column, [gpu_wheel(tmp_path / name, **kw)], HEAD, ROOT, FAM)


def test_other_tier_places_only_the_fast_set():
    fast = ["mojolearn/cuda_native/sm_89/_mojolearn_native_trees.so", "mojolearn/cuda_native/sm_89/_mojolearn_merged.json",
            "mojolearn/cuda_ptx/sm_80/_mojolearn_native.so", "mojolearn/hip_native/gfx942/_mojolearn_native_x_pmx.so",
            "mojolearn/cuda/sm_90a/_mojolearn_gbdt.so", "mojolearn/hip/_mojolearn_gbdt.so",   # legacy layouts
            "mojolearn/_mojolearn_native_trees_m1.so", "mojolearn/_mojolearn_merged.json"]   # the macOS flat set
    kept = ["mojolearn/cuda_native/sm_89/identical/_mojolearn_native_trees.so",
            "mojolearn/cuda_ptx/sm_80/identical/_mojolearn_merged.json", "mojolearn/identical/_mojolearn_native.so",
            "mojolearn/cuda_ptx/sm_80/PTX_BASELINE.json", "mojolearn/host/_mojolearn_native_trees_host.so",
            "mojolearn/host/_mojolearn_merged.json", "mojolearn/.libs/libMojolearnMath.so", "mojolearn/.dylibs/x.dylib",
            "mojolearn/ALPHA_API.md", "mojolearn/_backend.py", "mojolearn/cuda_native/sm_89/notes/_mojolearn_x.so",
            "mojolearn/cuda_native/notanarch/_mojolearn_x.so", "mojolearn/_mojolearn_tokenizer_fast.so",
            "mojolearn_nvidia-0.9.0.dist-info/RECORD"]
    assert [m for m in fast if not K.other_tier(m)] == []
    assert [m for m in kept if K.other_tier(m)] == []
    # a fast merged file holding a binding the identical process loads stays keyed
    tok = "mojolearn/_mojolearn_native_tokenizer.so"
    assert K.other_tier(tok) and not K.other_tier(tok, {tok: ["_mojolearn_tokenizer_fast"]})


def test_the_fast_tier_owes_no_lane(tmp_path):
    # THE 0.9.0 DEFECT: identical-only advance records against the release's `identical fast` wheels
    only = gkey(tmp_path, "only.whl")
    both = gkey(tmp_path, "both.whl", fast=b"FAST")
    assert both["digest"] == only["digest"] and both["members"] == only["members"]
    assert not [m for m in both["members"] if K.other_tier(m)]
    assert K.covered(only, both, LANES, FAM) == (LANES, {})
    # another fast build: still nothing owed; the macOS flat fast set likewise
    assert gkey(tmp_path, "both2.whl", fast=b"FAST2")["digest"] == only["digest"]
    assert gkey(tmp_path, "flat.whl", column="apple", flat_fast=b"M")["digest"] == gkey(
        tmp_path, "flat0.whl", column="apple")["digest"]
    # an identical change still owes its family
    moved = gkey(tmp_path, "moved.whl", linear=b"LIN2", fast=b"FAST")
    ok, why = K.covered(only, moved, LANES, FAM)
    assert ok == ["tree-a"] and set(why) == {"lin-a", "both", "unknown"}
    assert "identical/_mojolearn_native_linear.so" in why["lin-a"]
    # the fast binary an identical process loads at import is keyed: its change owes the lanes
    t1 = gkey(tmp_path, "t1.whl", tokenizer_fast=b"T1")
    assert gkey(tmp_path, "t2.whl", tokenizer_fast=b"T2")["digest"] != t1["digest"]


def test_the_ptx_manifest_is_keyed_on_its_identical_rows(tmp_path):
    name = "mojolearn/cuda_ptx/sm_80/PTX_BASELINE.json"
    only = gkey(tmp_path, "only.whl")
    # an identical-only manifest keeps the digest the rule before this one gave it: old records stay usable
    with zipfile.ZipFile(tmp_path / "only.whl") as z:
        doc = json.loads(z.read(name))
    assert only["members"][name] == K.digest({k: v for k, v in doc.items() if k != "source_commit"})
    assert gkey(tmp_path, "both.whl", fast=b"FAST")["members"][name] == only["members"][name]
    # an identical row that changes moves the manifest
    doc2 = dict(doc, files=[dict(doc["files"][0], sha256="9" * 64)])
    assert gkey(tmp_path, "c.whl", ptx=json.dumps(doc2))["members"][name] != only["members"][name]
    # fail closed: not JSON, or a tier list of another shape -> the whole file
    assert gkey(tmp_path, "d.whl", ptx=b"not json")["members"][name] == K.sha256_bytes(b"not json")
    odd = json.dumps(dict(doc, files={"identical/x.so": 1})).encode()
    assert gkey(tmp_path, "e.whl", ptx=odd)["members"][name] == K.sha256_bytes(odd)


def test_a_stored_key_with_fast_members_is_read_through_the_rule(tmp_path):
    # a record made before the rule from a wheel that carried a fast set (the Apple wheel's flat Metal set): its
    # key holds the fast members; the release's key does not; no bucket moves
    new = gkey(tmp_path, "new.whl", column="apple", flat_fast=b"M")
    with zipfile.ZipFile(tmp_path / "new.whl") as z:
        extra = {m: K.sha256_bytes(z.read(m)) for m in z.namelist() if K.other_tier(m)}
    assert extra and not set(extra) & set(new["members"])
    members = dict(new["members"], **extra)
    old = dict(new, members=members, member_bucket=K.member_buckets(members, {}, FAM),
               digest=K.digest(dict(column="apple", members=members, harness=new["harness"])))
    assert old["digest"] != new["digest"]
    assert K.covered(old, new, LANES, FAM) == (LANES, {})
    assert not [m for m in K.changed_members(old, new) if m in extra]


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


# ---------------------------------------------------------------- the harness, per lane (lane content-key-per-lane)
# A fake harness in its own git repository: the core (lane tables, a fixture, one core lane, the two table readers)
# and four fragments: alpha (a helper and two lanes), beta (a lane that calls alpha's helper), gamma (independent,
# with an import-time constant), delta (reaches the harness by `__file__`). Each test commits an edit and compares.
CORE = '''import os
LANES = {}


def lane(name):
    def deco(fn):
        LANES[name] = fn
        return fn
    return deco


def fixture(n):
    return list(range(n))


LANE_REVISIONS = {
    "core-a": "rev-1",
    "frag-a": "rev-1",  # a comment inside the table
}
NON_SIZE_REVISIONS = {
    "core-a": "the note",
    "frag-b": ("two " "parts"),
}


@lane("core-a")
def _(ml):
    return fixture(4)


def stale_revision_lanes(record):
    return sorted(n for n, r in LANE_REVISIONS.items() if record.get(n) != r)


def _run_reference(args):
    def dump(complete):
        return dict(lane_revisions=dict(LANE_REVISIONS))
    return dump
'''
FRAGMENTS = {
    "alpha.py": '''def _alpha_rows(n):
    return fixture(n)[::2]


@lane("frag-a")
def _(ml):
    return _alpha_rows(8)


@lane("frag-a2")
def _(ml):
    return _alpha_rows(6)
''',
    "beta.py": '''@lane("frag-b")
def _(ml):
    rows = 3
    return _alpha_rows(rows)
''',
    "gamma.py": '''_GAMMA_N = 5


def _gamma_once():
    return 1


_GAMMA_SEED = _gamma_once()


@floor(rows=(5, "2026-12-02 lane content-key-per-lane: the test fixture"))
@lane("frag-c")
def _(ml):
    return fixture(_GAMMA_N)
''',
    "delta.py": '''@lane("frag-d")
def _(ml):
    return os.path.dirname(__file__)
''',
}
H_LANES = ["core-a", "frag-a", "frag-a2", "frag-b", "frag-c", "frag-d"]
H_FAM = RF.Families(dict(schema=RF.SCHEMA, families={"shared": ["_mojolearn"],
                                                        "linear": ["_mojolearn_linear", "_mojolearn_ridge"],
                                                        "trees": ["_mojolearn_trees"]},
                         lanes={lane: "linear" for lane in H_LANES}))


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def harness_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tools" / "identity_lanes").mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.invalid")
    git(repo, "config", "user.name", "t")
    (repo / "tools" / "identity_break.py").write_text(CORE)
    for name, text in FRAGMENTS.items():
        (repo / "tools" / "identity_lanes" / name).write_text(text)
    (repo / "tools" / "identity_lanes" / "coverage.tsv").write_text("arm\tlane\n")
    (repo / "tools" / "record_identity_column.sh").write_text("#!/bin/sh\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "harness")
    return repo, git(repo, "rev-parse", "HEAD")


def edit(repo, path, old, new):
    p = repo / path
    text = p.read_text()
    assert old in text, (path, old)
    p.write_text(text.replace(old, new, 1))
    git(repo, "commit", "-q", "-am", "edit " + path)
    return git(repo, "rev-parse", "HEAD")


def hkey(tmp_path, repo, commit, name, copies=None, **kw):
    """The key of a fake core wheel recorded with the harness at COMMIT; COPIES: the harness copies the wheel carries
    ({commit: copy that commit's harness} or {member: bytes})."""
    path = wheel(tmp_path / name, **kw)
    if copies:
        with zipfile.ZipFile(path, "a") as z:
            for member, data in copies.items():
                z.writestr(member, data)
    return K.column_key("cpu", [path], commit, repo, H_FAM)


def copies_at(repo, commit):
    out = {"mojolearn/_identity_break.py": git(repo, "show", commit + ":tools/identity_break.py") + "\n"}
    for name in FRAGMENTS:
        out["mojolearn/_identity_lane_" + name] = git(repo, "show", "%s:tools/identity_lanes/%s" % (commit, name)) + "\n"
    return out


def owed(old, new, repo):
    ok, why = K.covered(old, new, H_LANES, H_FAM, root=repo)
    assert sorted(ok + list(why)) == sorted(H_LANES)
    return sorted(why), why


def test_one_lanes_revision_bump_owes_only_that_lane(tmp_path):
    repo, c0 = harness_repo(tmp_path)
    a = hkey(tmp_path, repo, c0, "a.whl")
    c1 = edit(repo, "tools/identity_break.py", '"frag-a": "rev-1",', '"frag-a": "rev-2",')
    lanes, why = owed(a, hkey(tmp_path, repo, c1, "b.whl"), repo)
    assert lanes == ["frag-a"] and "LANE_REVISIONS['frag-a']" in why["frag-a"]
    c2 = edit(repo, "tools/identity_break.py", '"the note"', '"the note, and a second sentence"')
    assert owed(a, hkey(tmp_path, repo, c2, "c.whl"), repo)[0] == ["core-a", "frag-a"]   # c2 holds c1's bump too
    # a comment inside a table, and a new entry for a lane no record holds: no lane is owed
    c3 = edit(repo, "tools/identity_break.py", "# a comment inside the table", "# another comment\n    \"x\": \"r\",")
    assert owed(hkey(tmp_path, repo, c2, "d.whl"), hkey(tmp_path, repo, c3, "e.whl"), repo)[0] == []


def test_a_core_byte_change_owes_every_lane(tmp_path):
    repo, c0 = harness_repo(tmp_path)
    a = hkey(tmp_path, repo, c0, "a.whl")
    for i, (old, new) in enumerate([("return list(range(n))", "return list(range(n + 1))"),
                                    ("import os\n", "import os  # a comment outside the tables\n")]):
        c = edit(repo, "tools/identity_break.py", old, new)
        lanes, why = owed(a, hkey(tmp_path, repo, c, "b%d.whl" % i), repo)
        assert lanes == H_LANES and "the harness changed" in why["frag-c"] and "outside the lane tables" in why["frag-c"]
    # the recorder and a fragment directory data file are shared too
    a = hkey(tmp_path, repo, git(repo, "rev-parse", "HEAD"), "c.whl")
    c = edit(repo, "tools/identity_lanes/coverage.tsv", "arm", "arm2")
    assert owed(a, hkey(tmp_path, repo, c, "d.whl"), repo)[0] == H_LANES


def test_a_changed_fragment_owes_its_lanes_and_the_lanes_that_reach_it(tmp_path):
    repo, c0 = harness_repo(tmp_path)
    a = hkey(tmp_path, repo, c0, "a.whl")
    # gamma's lane body: gamma's lane, and delta's (it reaches every fragment through __file__)
    c1 = edit(repo, "tools/identity_lanes/gamma.py", "return fixture(_GAMMA_N)", "return fixture(_GAMMA_N + 1)")
    assert owed(a, hkey(tmp_path, repo, c1, "b.whl"), repo)[0] == ["frag-c", "frag-d"]
    # alpha's helper: alpha's lanes, beta's (it calls the helper) and delta's; never gamma's or the core's
    c2 = edit(repo, "tools/identity_lanes/alpha.py", "[::2]", "[::3]")
    lanes, why = owed(hkey(tmp_path, repo, c1, "c.whl"), hkey(tmp_path, repo, c2, "d.whl"), repo)
    assert lanes == ["frag-a", "frag-a2", "frag-b", "frag-d"] and "alpha.py" in why["frag-b"]
    # beta alone: beta's lane and delta's
    c3 = edit(repo, "tools/identity_lanes/beta.py", "rows = 3", "rows = 4")
    assert owed(hkey(tmp_path, repo, c2, "e.whl"), hkey(tmp_path, repo, c3, "f.whl"), repo)[0] == ["frag-b", "frag-d"]


def test_a_fragments_import_time_code_owes_every_lane(tmp_path):
    # what runs when the harness loads a fragment runs in every lane's process: a module-level statement, a
    # decorator's arguments, and the body of a function that import-time code calls
    repo, c0 = harness_repo(tmp_path)
    for i, (old, new) in enumerate([("_GAMMA_N = 5", "_GAMMA_N = 6"), ("return 1", "return 2"),
                                    ("(5, \"2026", "(4, \"2026")]):
        a = hkey(tmp_path, repo, git(repo, "rev-parse", "HEAD"), "a%d.whl" % i)
        c = edit(repo, "tools/identity_lanes/gamma.py", old, new)
        lanes, why = owed(a, hkey(tmp_path, repo, c, "b%d.whl" % i), repo)
        assert lanes == H_LANES and "gamma.py, the code that runs when it loads" in why["core-a"], (old, why["core-a"])


def test_what_cannot_be_split_owes_every_lane(tmp_path):
    repo, c0 = harness_repo(tmp_path)
    a = hkey(tmp_path, repo, c0, "a.whl")
    # a lane table read by a lane body: the tables are not split, so a bump moves the core
    c1 = edit(repo, "tools/identity_break.py", "return fixture(4)", "return fixture(len(LANE_REVISIONS))")
    b = hkey(tmp_path, repo, c1, "b.whl")
    c2 = edit(repo, "tools/identity_break.py", '"frag-a": "rev-1",', '"frag-a": "rev-2",')
    lanes, why = owed(b, hkey(tmp_path, repo, c2, "c.whl"), repo)
    assert lanes == H_LANES and "lane tables not split: LANE_REVISIONS is used at line" in why["frag-c"]
    # a lane with a computed name: its fragment is read whole by every lane
    repo2, d0 = harness_repo(tmp_path / "two")
    d1 = edit(repo2, "tools/identity_lanes/gamma.py", '@lane("frag-c")', '@lane("frag-" + "c")')
    d = hkey(tmp_path, repo2, d1, "d.whl")
    d2 = edit(repo2, "tools/identity_lanes/gamma.py", "return fixture(_GAMMA_N)", "return fixture(_GAMMA_N + 1)")
    assert owed(d, hkey(tmp_path, repo2, d2, "e.whl"), repo2)[0] == H_LANES
    # a harness blob this clone does not hold
    e = dict(a, harness=dict(a["harness"], **{"tools/identity_lanes/beta.py": "1" * 40}))
    e["harness_digest"] = K.digest(e["harness"])
    e["digest"] = K.digest(dict(column="cpu", members=e["members"], harness=e["harness"]))
    lanes, why = owed(a, e, repo)
    assert lanes == H_LANES and "not in this clone" in why["frag-a"]


def test_a_batch_na_sentence_for_an_undeclared_lane_owes_nothing(tmp_path):
    # lane admit-batch-decl (2026-12-02): `_batch_decl("n/a:...", lanes)` was import-time code (core), so declaring
    # fn-rankdata's missing batch owed all 1107 lanes. A new sentence for a lane that had none owes nothing (the
    # admission takes its recorded n/a:UNDECLARED as the sentence: tools/admit_batch_decl.py), in its own fragment
    # or appended to an existing declaration; a changed or removed sentence owes that lane only; a callable or a
    # `revision=` declaration stays import-time code and owes every lane.
    repo, c0 = harness_repo(tmp_path)
    c1 = edit(repo, "tools/identity_lanes/gamma.py", "_GAMMA_N = 5\n", '_GAMMA_N = 5\n_GAMMA_NA = "n/a:gamma (whole)"\n')
    base = hkey(tmp_path, repo, c1, "a.whl")
    c2 = edit(repo, "tools/identity_lanes/alpha.py", "    return _alpha_rows(6)\n",
              '    return _alpha_rows(6)\n\n\n_batch_decl("n/a:alpha (a whole-input function)", "frag-a")\n')
    k2 = hkey(tmp_path, repo, c2, "b.whl")
    assert owed(base, k2, repo)[0] == []
    c3 = edit(repo, "tools/identity_lanes/alpha.py", 'function)", "frag-a")', 'function)", "frag-a", "frag-a2")')
    assert owed(base, hkey(tmp_path, repo, c3, "c.whl"), repo)[0] == []
    c4 = edit(repo, "tools/identity_lanes/gamma.py", "    return fixture(_GAMMA_N)\n",
              "    return fixture(_GAMMA_N)\n\n\n_batch_decl(_GAMMA_NA, \"frag-c\")\n")
    k4 = hkey(tmp_path, repo, c4, "d.whl")
    assert owed(base, k4, repo)[0] == []
    # the sentence changed: that lane only, named
    c5 = edit(repo, "tools/identity_lanes/alpha.py", "n/a:alpha (a whole-input function)", "n/a:alpha (other)")
    k5 = hkey(tmp_path, repo, c5, "e.whl")
    lanes, why = owed(k4, k5, repo)
    assert lanes == ["frag-a", "frag-a2"] and "its batch declaration" in why["frag-a"]
    # removed: owed too (its records carry a sentence the harness no longer writes)
    c6 = edit(repo, "tools/identity_lanes/gamma.py", "\n\n\n_batch_decl(_GAMMA_NA, \"frag-c\")\n", "\n")
    assert owed(k5, hkey(tmp_path, repo, c6, "f.whl"), repo)[0] == ["frag-c"]
    # a callable declaration and a revision= declaration are import-time code: every lane
    for i, decl in enumerate(['_batch_decl(_alpha_rows, "frag-b")', '_batch_decl("n/a:b", "frag-b", revision="r")']):
        k = hkey(tmp_path, repo, git(repo, "rev-parse", "HEAD"), "g%d.whl" % i)
        c = edit(repo, "tools/identity_lanes/beta.py", "    return _alpha_rows(rows)\n",
                 "    return _alpha_rows(rows)\n\n\n%s\n" % decl)
        assert owed(k, hkey(tmp_path, repo, c, "h%d.whl" % i), repo)[0] == H_LANES, decl
        edit(repo, "tools/identity_lanes/beta.py", "\n\n\n%s\n" % decl, "\n")
    # a comment beside a sentence is still a fragment byte change for its lanes
    k = hkey(tmp_path, repo, git(repo, "rev-parse", "HEAD"), "i.whl")
    c = edit(repo, "tools/identity_lanes/alpha.py", '_batch_decl("n/a:alpha', '# a note\n_batch_decl("n/a:alpha')
    assert owed(k, hkey(tmp_path, repo, c, "j.whl"), repo)[0] == ["frag-a", "frag-a2", "frag-b", "frag-d"]


def test_a_stored_record_of_the_older_format_is_judged_per_lane(tmp_path):
    # a record kept before this change: its key has the harness map and the bucket digests, no member_bucket. Its
    # harness is read from the blobs it names, so a bump owes one lane, and a family member change only its family
    repo, c0 = harness_repo(tmp_path)
    old = hkey(tmp_path, repo, c0, "a.whl")
    old.pop("member_bucket")
    store, src = tmp_path / "store", tmp_path / "rec"
    src.mkdir()
    K.deposit(store, "cpu", old, src, H_LANES)
    c1 = edit(repo, "tools/identity_break.py", '"frag-a": "rev-1",', '"frag-a": "rev-2",')
    new = hkey(tmp_path, repo, c1, "b.whl")
    taken, left = K.cover(store, "cpu", [new], H_LANES, H_FAM, root=repo)
    assert sorted(left) == ["frag-a"] and sorted(taken[0][1]) == sorted(set(H_LANES) - {"frag-a"})
    fam2 = RF.Families(dict(schema=RF.SCHEMA, families=H_FAM.families, lanes={"frag-a": "trees", "frag-b": "linear"}))
    lin = hkey(tmp_path, repo, c1, "c.whl", linear=b"LIN2")
    assert sorted(K.covered(old, lin, ["frag-a", "frag-b"], fam2, root=repo)[1]) == ["frag-a", "frag-b"]
    same = hkey(tmp_path, repo, c0, "d.whl", linear=b"LIN2")       # same harness, linear member changed
    ok, why = K.covered(old, same, ["frag-a", "frag-b"], fam2, root=repo)
    assert ok == ["frag-a"] and list(why) == ["frag-b"]


def test_the_wheels_harness_copies_are_judged_per_lane(tmp_path):
    # the wheels carry the harness (mojolearn/_identity_break.py, mojolearn/_identity_lane_<id>.py): a release's
    # wheels are built at the new commit, so their copies differ wherever the harness does. When each key's copies
    # are its own harness byte for byte, a changed copy is the harness change judged per lane, not a `shared` member
    repo, c0 = harness_repo(tmp_path)
    a = hkey(tmp_path, repo, c0, "a.whl", copies=copies_at(repo, c0))
    c1 = edit(repo, "tools/identity_lanes/gamma.py", "return fixture(_GAMMA_N)", "return fixture(_GAMMA_N + 1)")
    b = hkey(tmp_path, repo, c1, "b.whl", copies=copies_at(repo, c1))
    assert "mojolearn/_identity_lane_gamma.py" in K.changed_members(a, b)
    assert K.copies_match(a, repo) and K.copies_match(b, repo)
    assert owed(a, b, repo)[0] == ["frag-c", "frag-d"]
    a.pop("member_bucket")
    b.pop("member_bucket")                                          # two keys of the older format: the same
    assert owed(a, b, repo)[0] == ["frag-c", "frag-d"]
    # a copy that is not its harness (another build's file): a shared member changed, every lane
    bad = copies_at(repo, c1)
    bad["mojolearn/_identity_lane_beta.py"] += "# edited in the wheel\n"
    c = hkey(tmp_path, repo, c1, "c.whl", copies=bad)
    assert not K.copies_match(c, repo)
    assert owed(a, c, repo)[0] == H_LANES
    # a missing copy: the wheel's harness is not its map, every lane
    short = copies_at(repo, c1)
    short.pop("mojolearn/_identity_lane_delta.py")
    assert owed(a, hkey(tmp_path, repo, c1, "d.whl", copies=short), repo)[0] == H_LANES


def test_the_real_harness_splits(tmp_path):
    # this checkout's harness reads per lane: both tables split, every fragment lane literal, and a bump of one
    # lane's revision in a copy of the core owes that lane only
    h = K.harness(HEAD)
    v = K.harness_view(h)
    assert not v["why"] and not v["split"] and set(v["tables"]) == set(K.LANE_TABLES)
    assert len(v["lane_fragments"]) > 500
    lane, rev = sorted(v["tables"]["LANE_REVISIONS"].items())[0]
    text = (ROOT / K.HARNESS_CORE).read_bytes()
    assert text.count(('"%s": "%s"' % (lane, rev)).encode()) == 1
    bumped = text.replace(('"%s": "%s"' % (lane, rev)).encode(), ('"%s": "%s-x"' % (lane, rev)).encode())
    blob = subprocess.run(["git", "-C", str(ROOT), "hash-object", "-w", "--stdin"], input=bumped,
                          capture_output=True, check=True).stdout.decode().strip()
    every, per = K.harness_owed(h, dict(h, **{K.HARNESS_CORE: blob}), [lane, "gbdt-monotone", "dbscan"])
    assert every == "" and list(per) == [lane]


def test_a_refused_cell_in_a_stored_record_owes_its_lane_again(tmp_path):
    # coordinator 2026-12-02: the Apple record d07139133ab6-20261202T062236 held psd-byte-lm-corpus REFUSED (a
    # long-process Metal corruption; alone it matches NVIDIA). A REFUSED, DIVERGENT or hashless cell is not a record:
    # the entry does not stand for that lane, which records again; N/A cells with their words are records
    store, src = tmp_path / "store", tmp_path / "rec"
    (src / "w0").mkdir(parents=True)
    cells = {"lin-a/base": dict(verdict="STABLE", hashes=["ab"]), "lin-a/wide": dict(verdict="N/A", hashes=["n/a:x"]),
             "tree-a/base": dict(verdict="STABLE", hashes=["cd"]), "tree-a/odd": dict(verdict="REFUSED", hashes=[]),
             "both/base": dict(verdict="DIVERGENT", hashes=["ef"]), "unknown/base": dict(verdict="STABLE", hashes=[])}
    (src / "w0" / "cpu.lanes-1.identical.json").write_text(json.dumps(dict(cells=cells)))
    k = key(tmp_path, "a.whl")
    entry = K.deposit(store, "cpu", k, src, LANES)
    taken, why = K.cover(store, "cpu", [k], LANES, FAM)
    assert [(e["path"], l) for e, l in taken] == [(entry, ["lin-a"])]
    assert sorted(why) == ["both", "tree-a", "unknown"]
    assert "refused in the stored record: tree-a/odd REFUSED" in why["tree-a"]
    # a newer entry that recorded the lane again (usable) stands for it
    src2 = tmp_path / "rec2"
    (src2 / "w0").mkdir(parents=True)
    (src2 / "w0" / "cpu.lanes-2.identical.json").write_text(json.dumps(dict(cells={
        "tree-a/odd": dict(verdict="STABLE", hashes=["11"])})))
    e2 = K.deposit(store, "cpu", dict(k, digest="1" * 64), src2, ["tree-a"])
    taken, why = K.cover(store, "cpu", [k], LANES, FAM)
    assert sorted(why) == ["both", "unknown"] and ("tree-a" in [l for e, ls in taken for l in ls])
    # an unreadable record file: the entry stands for no lane
    (src / "w0" / "cpu.lanes-3.identical.json").write_text('{"cells": ')
    e3 = K.deposit(store, "cpu", dict(k, digest="2" * 64), src, ["lin-a"])
    assert "is not read" in K.unusable_lanes(e3)["*"]
