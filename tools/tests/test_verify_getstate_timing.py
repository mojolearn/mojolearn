"""Lane verify-getstate-timing (2026-12-02): the `__getstate__` endpoint fixture drops _digest_fields.NOT_STATE
(fit_loop_'s wall seconds) and nothing else; only the listed verify fixture modules may be repacked into the frozen
wheels; the admission may differ from its freeze in them; endpoint captures of other fixture bytes are set aside."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import identity_at_freeze as F  # noqa: E402
import wheel_table_repack as W  # noqa: E402

FIXTURE = "mojolearn/_verify_api_estimators.py"


def encodings(states):
    """[encode(state_output(s)), encode(s)] per state, in a fresh process loading the checkout's verify modules under
    a bare package stub (as tools/admit_public_references.py does: no bindings)."""
    code = ("import sys, json, numpy as np; sys.path.insert(0, %r); import admit_public_references as P; "
            "P.tree_modules(%r); import importlib; "
            "E = importlib.import_module('mojolearn._verify_api_estimators'); "
            "A = importlib.import_module('mojolearn._verify_api'); "
            "states = json.loads(sys.stdin.read()); "
            "states = [{k: (np.asarray(v, np.float32) if k.endswith('_') and k != 'fit_loop_' else v) "
            "for k, v in s.items()} for s in states]; "
            "print(json.dumps([[repr(A.encode(E.state_output(s))), repr(A.encode(s))] for s in states]))"
            % (str(ROOT / "tools"), str(ROOT)))
    p = subprocess.run([sys.executable, "-I", "-c", code], input=json.dumps(states), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def test_fit_loop_timing_no_longer_differs_but_a_real_state_difference_does():
    base = {"_mojolearn_fitted": True, "cluster_centers_": [[0.5, 0.25], [1.0, 2.0]], "copy_x": True,
            "device": "gpu", "fit_loop_": [1, {"float64": 0.0123}]}
    timing = dict(base, fit_loop_=[1, {"float64": 0.9876}])
    state = dict(base, cluster_centers_=[[0.5, 0.25], [1.0, 2.5]])
    (b_out, b_raw), (t_out, t_raw), (s_out, s_raw) = encodings([base, timing, state])
    assert b_raw != t_raw            # the raw state differed on the timing (the 0.9.0 defect)
    assert b_out == t_out            # the endpoint output no longer does
    assert b_out != s_out            # a fitted-state difference still differs, bit for bit
    assert "fit_loop_" not in b_out and "cluster_centers_" in b_out and "device" in b_out


def make_wheel(path, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    files = {"mojolearn/__init__.py": b"x = 1\n", "mojolearn/_mojolearn.so": b"\x7fELF",
             W.TABLE_MEMBER: b'{"records": []}', FIXTURE: b"def f():\n    return 1\n",
             "mojolearn/_verify_api_neural.py": b"y = 2\n"}
    files.update(extra or {})
    record = "".join("%s,%s,%d\n" % (n, W.record_hash(d), len(d)) for n, d in files.items())
    record += "mojolearn_core-0.9.0.dist-info/RECORD,,\n"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in files.items():
            z.writestr(n, d)
        z.writestr("mojolearn_core-0.9.0.dist-info/RECORD", record)
    return path


def test_repack_replaces_only_a_listed_verify_fixture_and_keeps_the_table(tmp_path):
    wheel = make_wheel(tmp_path / "in" / "mojolearn_core-0.9.0-py3-none-x.whl")
    new = tmp_path / "fixture.py"
    new.write_bytes((ROOT / "bindings" / FIXTURE).read_bytes())
    doc = W.repack(wheel, None, tmp_path / "out", {FIXTURE: str(new)})
    out = Path(doc["output"]["path"])
    before, after = W.members(wheel), W.members(out)
    assert {n for n in before if before[n] != after[n]} == {FIXTURE, "mojolearn_core-0.9.0.dist-info/RECORD"}
    assert doc["table"]["old_sha256"] == doc["table"]["new_sha256"] and doc["table"]["source"] == "kept as built"
    with zipfile.ZipFile(out) as z:
        assert z.read(FIXTURE) == new.read_bytes()
        assert "%s,%s,%d" % (FIXTURE, W.record_hash(new.read_bytes()), len(new.read_bytes())) in \
            z.read("mojolearn_core-0.9.0.dist-info/RECORD").decode()


@pytest.mark.parametrize("member", ["mojolearn/_verify_api_neural.py", "mojolearn/__init__.py"])
def test_repack_refuses_a_python_module_not_listed(tmp_path, member):
    wheel = make_wheel(tmp_path / "in" / "w.whl")
    new = tmp_path / "x.py"
    new.write_text("y = 3\n")
    with pytest.raises(W.RepackError, match="not a listed verify fixture"):
        W.repack(wheel, None, tmp_path / "out", {member: str(new)})
    assert not (tmp_path / "out" / "w.whl").exists()


def test_a_listed_fixture_that_reaches_a_private_product_module_is_refused(tmp_path):
    wheel = make_wheel(tmp_path / "in" / "w.whl")
    new = tmp_path / "x.py"
    for text in ("from ._native_door import run\n", "def f():\n    from mojolearn._host import x\n"):
        new.write_text(text)
        with pytest.raises(W.RepackError, match="reaches only public names"):
            W.repack(wheel, None, tmp_path / "out", {FIXTURE: str(new)})


def test_one_list_of_verify_fixtures():
    assert tuple("bindings/" + m for m in W.VERIFY_FIXTURE_MODULES) == F.VERIFY_FIXTURES
    for rel in F.VERIFY_FIXTURES:
        assert not F.is_record_output(rel)   # a lane record made at another commit still owes a change here


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def commit(repo, files):
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c")
    return git(repo, "rev-parse", "HEAD")


def test_the_admission_may_differ_from_its_freeze_in_the_listed_fixtures_only(tmp_path):
    repo = tmp_path / "src"
    repo.mkdir()
    git(repo, "init", "-q")
    freeze = commit(repo, {F.VERIFY_FIXTURES[0]: "a = 1\n", "bindings/mojolearn/_verify_api_neural.py": "n = 1\n"})
    admitted = commit(repo, {F.VERIFY_FIXTURES[0]: "a = 2\n", F.TABLE_PATH: "{}"})
    assert F.source_equal(repo, freeze, admitted, admission=True)
    assert not F.source_equal(repo, freeze, admitted)   # a lane record's staleness check still sees it
    other = commit(repo, {"bindings/mojolearn/_verify_api_neural.py": "n = 2\n"})
    assert not F.source_equal(repo, freeze, other, admission=True)


def test_endpoint_captures_of_other_fixture_sources_are_set_aside():
    import admit_public_references as P

    class Api:
        @staticmethod
        def sources():
            return {"estimators": "new"}
    caps = {"endpoints": {"nvidia": [("old.json", {"sources": {"estimators": "old"}}),
                                     ("new.json", {"sources": {"estimators": "new"}})],
                          "apple": [("old-apple.json", {"sources": {"estimators": "old"}})]},
            "tape": {"nvidia": [("t.json", {})]}}
    said = []
    out = P.current_only(caps, Api, said.append)
    assert [p for p, _ in out["endpoints"]["nvidia"]] == ["new.json"]
    assert "apple" not in out["endpoints"]          # left with none: the column is OWED, nothing admitted from fewer
    assert out["tape"] == caps["tape"] and len(said) == 2


def test_cpu_sides_of_two_boxes_that_disagree_are_refused():
    # round 2: the CPU column's witness is the agreed CPU-side capture; every box's CPU side must agree with it
    import admit_public_references as P

    class Api:
        @staticmethod
        def differences(a, b):
            return ["output differs: " + e for e in a["expected"] if a["endpoints"][e] != b["endpoints"][e]]

        @staticmethod
        def admit(columns):
            return dict(columns=sorted(columns))
    cap = lambda v: {"endpoints": {"x": {"status": "captured", "output": v}}}
    caps = {"endpoints": {c: [(c + ".json", cap(1))] for c in ("nvidia", "amd", "apple")},
            "endpoints-cpu": {"nvidia": [("n-cpu.json", cap(1))], "amd": [("a-cpu.json", cap(1))]}}
    assert P.admit_endpoints(caps, Api)["columns"] == ["cpu", "cuda", "hip", "metal"]
    caps["endpoints-cpu"]["amd"] = [("a-cpu.json", cap(2))]
    with pytest.raises(P.AdmitError, match="two CPU-side captures differ"):
        P.admit_endpoints(caps, Api)
