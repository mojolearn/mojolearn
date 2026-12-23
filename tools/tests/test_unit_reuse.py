# SPDX-License-Identifier: Apache-2.0
"""Tool tests for tools/ops/unit_reuse.py (lane w755): `capi_split.py build --reuse-from DIR` takes a library of an
earlier build's directory only on an equal key and unchanged bytes, and says why every other library compiles.

No compiler runs. The keys are made by the module's own `tree_facts` over small staged trees (the real closure walk,
tools/ops/core_reach.py), with a given compiler, system and column part; the "libraries" are small files.

    python3 -m pytest -q tools/tests/test_unit_reuse.py
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bincache  # noqa: E402
import capi_split  # noqa: E402
import unit_reuse as ur  # noqa: E402
import unit_store as us  # noqa: E402

TARGET, MODE = "host", "identical"
FLAGS = ["-D", "MOJOLEARN_NUMERIC_IDENTICAL=1"]
MAP = {"front": {"root": "capi/front.mojo", "overlay": {}, "function_rows": []},
       "units": [{"unit": "alpha", "root": "capi/alpha.mojo", "families": [1], "note": "the first"},
                 {"unit": "beta", "root": "capi/beta.mojo", "families": [2], "note": "the second"}]}
ROOTS = [("front", "capi/front.mojo"), ("alpha", "capi/alpha.mojo"), ("beta", "capi/beta.mojo")]
COMPILER = {"compiler_sha256": "c" * 64, "version": "Mojo 1.2.0", "precompiled_packages": {}}
SOURCES = {
    "capi/front.mojo": "from core.shared import shared\nfrom core.front_only import front_only\n",
    "capi/alpha.mojo": "from core.shared import shared\nfrom core.alpha_only import alpha_only\n",
    "capi/beta.mojo": "from core.beta_only import beta_only\n",
    "core/shared.mojo": "def shared():\n    pass\n",
    "core/front_only.mojo": "def front_only():\n    pass\n",
    "core/alpha_only.mojo": "def alpha_only():\n    pass\n",
    "core/beta_only.mojo": "def beta_only():\n    pass\n",
    "core/nobody.mojo": "def nobody():\n    pass\n",
}


@pytest.fixture(autouse=True)
def column(monkeypatch):
    """The key's machine part, fixed: the tests ask what a change of each input does, not what this machine is."""
    state = {"common": b"column", "compiler": dict(COMPILER)}
    monkeypatch.setattr(ur, "compiler_facts", lambda repo: dict(state["compiler"]))
    monkeypatch.setattr(ur, "step_inputs", lambda target, repo: {"file pixi.lock": state["common"].decode()})
    monkeypatch.setattr(ur.core_reach, "build_common", lambda target, mode, flags: state["common"] + repr(flags).encode())
    monkeypatch.setattr(us, "system_fields", lambda environ=None: {"os": "test"})
    monkeypatch.setattr(us, "refusal", lambda environ, flags=(): "")
    monkeypatch.setattr(capi_split, "identical_key_skip", lambda tree, mode, flags: frozenset())
    return state


def staged(tmp_path, name, **edits):
    tree = tmp_path / name
    for rel, text in dict(SOURCES, **{k.replace("__", "/") + ".mojo": v for k, v in edits.items()}).items():
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text(text)
    return tree


def facts(tree, m=MAP, flags=FLAGS):
    return ur.tree_facts(m, tree, ROOTS, TARGET, MODE, flags, 1)


def moved(a, b):
    return sorted(n for n in a.key if a.key[n] != b.key[n])


def reuse(tree, out, source, m=MAP, **kw):
    return ur.Reuse(m, tree, ROOTS, TARGET, MODE, FLAGS, out, source, workers=1, name_problem=lambda p: "", **kw)


def compiled(r, out, roots, tag=b"one", failed=()):
    """What capi_split.py build does with the roots left: each library written, its passed record in units.json."""
    rows, fronts = us.read_units(out)
    for name, _root in roots:
        path = Path(out) / r.facts.file[name]
        path.write_bytes(b"library " + name.encode() + b" " + tag)
        if name in failed:
            continue
        sha = bincache.sha256_file(path)
        if name == "front":
            fronts[r.front_file] = {"seams": dict(r.facts.seams), "sha256": sha}
        else:
            rows = [x for x in rows if x.get("unit") != name]
            rows.append({"unit": name, "file": path.name, "front": r.front_file, "sha256": sha,
                         "seam": r.facts.seams[name]})
    us.write_units(Path(out), rows, fronts)
    r.record()


def first_build(tmp_path, **kw):
    tree, out = staged(tmp_path, "tree1"), tmp_path / "out1"
    r = reuse(tree, out, tmp_path / "nothing-there")
    left = r.take(ROOTS)
    assert left == ROOTS  # no earlier directory: everything compiles
    compiled(r, out, left, **kw)
    return tree, out


# ---- the key

def test_a_changed_closure_file_changes_the_key_and_an_unrelated_file_does_not(tmp_path):
    base = facts(staged(tmp_path, "a"))
    assert moved(base, facts(staged(tmp_path, "b"))) == []
    assert moved(base, facts(staged(tmp_path, "c", core__beta_only="def beta_only():\n    return\n"))) == ["beta"]
    assert moved(base, facts(staged(tmp_path, "d", core__shared="def shared():\n    return\n"))) == ["alpha", "front"]
    assert moved(base, facts(staged(tmp_path, "e", core__nobody="def nobody():\n    return\n"))) == []


def test_a_changed_flag_compiler_build_step_map_row_or_tool_version_changes_the_key(tmp_path, column, monkeypatch):
    tree = staged(tmp_path, "a")
    base = facts(tree)
    everything = ["alpha", "beta", "front"]
    assert moved(base, facts(tree, flags=FLAGS + ["-D", "X=1"])) == everything
    column["compiler"] = dict(COMPILER, compiler_sha256="d" * 64)
    assert moved(base, facts(tree)) == everything
    column["compiler"] = dict(COMPILER)
    column["common"] = b"another build step"
    assert moved(base, facts(tree)) == everything
    column["common"] = b"column"
    m = json.loads(json.dumps(MAP))
    m["units"][0]["families"] = [1, 3]
    assert moved(base, facts(tree, m)) == ["alpha"]
    m = json.loads(json.dumps(MAP))
    m["units"][0]["note"] = "a note no build step reads"
    assert moved(base, facts(tree, m)) == []
    monkeypatch.setattr(ur, "TOOL", "mojolearn.unit-reuse.v0")
    assert moved(base, facts(tree)) == everything


# ---- a build

def test_an_unchanged_tree_takes_every_library_and_compiles_none(tmp_path):
    tree, out1 = first_build(tmp_path)
    out2 = tmp_path / "out2"
    r = reuse(tree, out2, out1)
    assert r.take(ROOTS) == []
    r.record()
    for name, file in r.facts.file.items():
        assert not (out2 / file).is_symlink() and (out2 / file).read_bytes() == (out1 / file).read_bytes()
    assert "REUSE built=0 reused=3 of 3" in r.summary()
    rows, fronts = us.read_units(out2)
    assert sorted(x["unit"] for x in rows) == ["alpha", "beta"] and fronts[r.front_file]["seams"] == r.facts.seams
    lines, why = ur.read_keys(out2)
    assert not why and lines["alpha"]["source"] == "reused from %s key %s" % (out1, r.facts.key["alpha"])
    # a third build takes from the second as it would from the first
    third = reuse(tree, tmp_path / "out3", out2)
    assert third.take(ROOTS) == []


def test_one_changed_file_compiles_the_libraries_that_reach_it_and_names_it(tmp_path):
    _tree, out1 = first_build(tmp_path)
    tree = staged(tmp_path, "tree2", core__shared="def shared():\n    return\n")
    out2 = tmp_path / "out2"
    r = reuse(tree, out2, out1)
    assert [n for n, _root in r.take(ROOTS)] == ["front", "alpha"]
    causes = (out2 / "logs" / ur.CAUSES).read_text().splitlines()
    assert "REBUILD alpha: core/shared.mojo changed" in causes and "REBUILD front: core/shared.mojo changed" in causes
    assert causes[0] == "CAUSE core/shared.mojo -> 2 libraries: alpha,front"
    assert not any("beta" in line for line in causes)
    compiled(r, out2, [x for x in ROOTS if x[0] != "beta"], tag=b"two")
    lines, _why = ur.read_keys(out2)
    assert lines["alpha"]["source"] == "built" and lines["beta"]["source"].startswith("reused from")
    assert "REUSE built=2 reused=1 of 3 (built: alpha,front; reused: beta" in r.summary()


def test_the_explain_form_writes_and_copies_nothing(tmp_path, capsys):
    _tree, out1 = first_build(tmp_path)
    tree = staged(tmp_path, "tree2", core__beta_only="def beta_only():\n    return\n", core__new="")
    out2 = tmp_path / "out2"
    reuse(tree, out2, out1).explain(ROOTS)
    said = capsys.readouterr().out
    assert "REBUILD beta: core/beta_only.mojo changed" in said and "EXPLAIN 1 of 3 libraries would compile: beta" in said
    assert not out2.exists()


@pytest.mark.parametrize("harm", ["same size, other bytes", "another size", "gone", "no record of passing",
                                  "another key file version", "no key file", "install name"])
def test_a_library_in_doubt_is_compiled(tmp_path, harm):
    tree, out1 = first_build(tmp_path)
    file = out1 / us.library_file("alpha", TARGET, MODE)
    doubted, name_problem = ["alpha"], (lambda p: "")
    if harm == "same size, other bytes":
        data = file.read_bytes()
        file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    elif harm == "another size":
        file.write_bytes(file.read_bytes() + b"x")
    elif harm == "gone":
        file.unlink()
    elif harm == "no record of passing":
        rows, fronts = us.read_units(out1)
        us.write_units(out1, [r for r in rows if r["unit"] != "alpha"], fronts)
    elif harm == "another key file version":
        table = out1 / ur.KEYS_TABLE
        table.write_text(table.read_text().replace(ur.TOOL, "mojolearn.unit-reuse.v0", 1))
        doubted = ["front", "alpha", "beta"]
    elif harm == "no key file":
        (out1 / ur.KEYS_TABLE).unlink()
        doubted = ["front", "alpha", "beta"]
    else:
        name_problem = (lambda p: "its install name is /elsewhere" if "alpha" in Path(p).name else "")
    r = ur.Reuse(MAP, tree, ROOTS, TARGET, MODE, FLAGS, tmp_path / "out2", out1, workers=1, name_problem=name_problem)
    assert [n for n, _root in r.take(ROOTS)] == doubted
    assert set(r.why) == set(doubted)


def test_an_input_that_cannot_be_read_compiles_everything_and_leaves_no_key_file(tmp_path, monkeypatch):
    tree, out1 = first_build(tmp_path)

    def unreadable(repo):
        raise ValueError("no readable compiler")
    monkeypatch.setattr(ur, "compiler_facts", unreadable)
    out2 = tmp_path / "out2"
    out2.mkdir()
    shutil.copy2(out1 / ur.KEYS_TABLE, out2 / ur.KEYS_TABLE)  # a record of an earlier build in the same directory
    r = reuse(tree, out2, out1)
    assert r.take(ROOTS) == ROOTS and not r.hits
    r.record()
    assert not (out2 / ur.KEYS_TABLE).exists() and "REUSE built=3 reused=0" in r.summary()


def test_a_red_front_leaves_the_units_to_the_next_build(tmp_path):
    tree, out1 = staged(tmp_path, "tree1"), tmp_path / "out1"
    r = reuse(tree, out1, tmp_path / "nothing-there")
    compiled(r, out1, r.take(ROOTS), failed=("front",))
    # the front's seams are this tree's (the units beside it are judged by them) and it is not recorded as passed
    assert us.read_units(out1)[1][r.front_file] == {"seams": r.facts.seams}
    second = reuse(tree, tmp_path / "out2", out1)
    assert [n for n, _root in second.take(ROOTS)] == ["front"]


def test_a_stopped_build_leaves_what_finished_to_the_next(tmp_path):
    tree, out1 = staged(tmp_path, "tree1"), tmp_path / "out1"
    r = reuse(tree, out1, tmp_path / "nothing-there")
    r.take(ROOTS)
    path = out1 / r.facts.file["beta"]
    path.write_bytes(b"library beta one")

    def describe(keys, name, p, paths, m):
        return ({"unit": name, "file": Path(p).name, "front": r.front_file, "sha256": bincache.sha256_file(p),
                 "seam": keys.seams[name]}, "v2:x", [])
    r.finished("beta", path, {}, describe=describe)
    # one whose own export check refuses it is not recorded
    other = out1 / r.facts.file["alpha"]
    other.write_bytes(b"library alpha one")
    r.finished("alpha", other, {}, describe=lambda *a: (None, "", ["does not export its entry"]))
    # (the build is stopped here: no end of build, no record())
    second = reuse(tree, tmp_path / "out2", out1)
    assert [n for n, _root in second.take(ROOTS)] == ["front", "alpha"] and list(second.hits) == ["beta"]


def test_the_compilers_facts_refuse_another_mojo_on_the_path(tmp_path, monkeypatch):
    monkeypatch.undo()
    home = tmp_path / ".pixi" / "envs" / "default" / "bin"
    home.mkdir(parents=True)
    (home / "mojo").write_text("the checkout's")
    other = tmp_path / "mojo"
    other.write_text("another")
    monkeypatch.setattr(ur.shutil, "which", lambda name: str(other))
    with pytest.raises(ValueError, match="is not the checkout's"):
        ur.compiler_facts(tmp_path)


def test_the_round_script_reuses_libraries_and_never_skips_a_test_group():
    import subprocess
    script = ROOT / "tools" / "ops" / "local_round.sh"
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0
    text = script.read_text()
    assert '--reuse-from "$FROM"' in text and "--slot --workers 1" in text  # the laptop's one compile at a time
    # every group the program lists runs, and the round is red unless as many are clean
    assert '"$D/capi_smoke" --parts' in text and '[ "$clean" = "$count" ] || RED=1' in text
    assert subprocess.run(["bash", str(script)], capture_output=True).returncode == 2  # a round needs its name


def test_the_module_is_in_no_librarys_key():
    # it changes no compiled byte; were it keyed, an edit of it would rebuild every library
    assert "tools/ops/unit_reuse.py" not in capi_split.KEY_BUILD
    source = (ROOT / "tools/ops/capi_split.py").read_text()
    assert "reuse.take(roots)" in source and "reuse.record()" in source and "-install_name" in source
