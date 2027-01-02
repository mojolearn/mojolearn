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
    state = {"common": b"column", "compiler": dict(COMPILER), "link": {"ld": "ld 1", "lief": "1.0.0"}, "system": {"os": "test"}}
    monkeypatch.setattr(ur, "compiler_facts", lambda repo: dict(state["compiler"]))
    monkeypatch.setattr(ur, "link_facts", lambda target, mode, repo: dict(state["link"]))
    monkeypatch.setattr(ur, "step_inputs", lambda target, repo: {"file pixi.lock": state["common"].decode()})
    monkeypatch.setattr(ur.core_reach, "build_common", lambda target, mode, flags: state["common"] + repr(flags).encode())
    monkeypatch.setattr(us, "system_fields", lambda environ=None: dict(state["system"]))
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
    # which verify tests are the unit's (tools/ops/gen_verify_table.py verify_units) is read by no build step either
    m["units"][0]["opt_in"] = {"seam": "x/seam.mojo", "param": "p", "value": "v"}
    m["units"][0]["session_tests"] = True
    assert moved(base, facts(tree, m)) == []
    monkeypatch.setattr(ur, "TOOL", "mojolearn.unit-reuse.v0")
    assert moved(base, facts(tree)) == everything


def test_the_link_the_machine_and_the_checkout_are_in_the_key(tmp_path, column, monkeypatch):
    # audit w755a: the linker, its environment and the LIEF that rewrites a library; and another checkout's library is
    # never taken, because the compiler writes the checkout's runtime directory into it
    tree = staged(tmp_path, "a")
    base, everything = facts(tree), ["alpha", "beta", "front"]
    for name, other in (("link", {"ld": "ld 2", "lief": "1.0.0"}), ("link", {"ld": "ld 1", "lief": "1.1.0"}),
                        ("link", {"ld": "ld 1", "lief": "1.0.0", "env SDKROOT": "/sdk"}), ("system", {"os": "newer"}),
                        ("compiler", dict(COMPILER, installed=["mojo-compiler-1.2.1"]))):
        kept, column[name] = column[name], other
        assert moved(base, facts(tree)) == everything, (name, other)
        column[name] = kept
    assert moved(base, facts(tree)) == []
    monkeypatch.setattr(capi_split, "REPO", tmp_path / "another-checkout")
    assert moved(base, facts(tree)) == everything


def test_the_link_facts_name_the_linkers_environment_lief_and_the_unkeyed_audits(tmp_path, monkeypatch):
    monkeypatch.undo()  # the module's own function, not the fixture's
    monkeypatch.setattr(bincache, "first_line", lambda cmd: "ld of " + " ".join(cmd))
    monkeypatch.setattr(ur, "lief_version", lambda target, mode: "1.0.0")
    audit = tmp_path / "tools/ops/macos_floor.py"
    audit.parent.mkdir(parents=True)
    audit.write_text("FLOOR = 1\n")
    one = ur.link_facts(TARGET, MODE, tmp_path, environ={"SDKROOT": "/sdk", "HOME": "/home"})
    assert one["ld"] == "ld of ld -v" and one["lief"] == "1.0.0" and one["env SDKROOT"] == "/sdk"
    assert one["env MACOSX_DEPLOYMENT_TARGET"] == "-" and not any("HOME" in k for k in one)
    audit.write_text("FLOOR = 2\n")
    two = ur.link_facts(TARGET, MODE, tmp_path, environ={"SDKROOT": "/sdk"})
    assert [k for k in one if one[k] != two[k]] == ["audit tools/ops/macos_floor.py"]
    # an audit that joined the keyed build steps is keyed once
    assert not set(ur.AUDIT_STEPS) & set(capi_split.KEY_BUILD) and all((ROOT / s).is_file() for s in ur.AUDIT_STEPS)


def test_the_lief_version_is_the_stages_own_and_a_python_that_cannot_say_is_refused(monkeypatch):
    host_math = capi_split.host_math
    monkeypatch.setattr(host_math, "owned_enabled", lambda: False)
    assert ur.lief_version(TARGET, MODE) == "-"  # the switch off: nothing is rewritten
    monkeypatch.setattr(host_math, "owned_enabled", lambda: True)
    assert ur.lief_version(TARGET, "fast") == "-"
    monkeypatch.setattr(host_math, "lief_python", lambda install=True: None)
    assert ur.lief_version(TARGET, MODE) == "-"
    monkeypatch.setattr(host_math, "lief_python", lambda install=True: "/usr/bin/false")
    with pytest.raises((ValueError, OSError)):
        ur.lief_version(TARGET, MODE)


def test_every_build_step_the_split_build_imports_is_keyed_or_changes_no_byte():
    # a step module added to capi_split.py that no key holds would let a library built by its older form be taken
    import re
    source = (ROOT / "tools/ops/capi_split.py").read_text()
    modules = {m for m in re.findall(r"^import (\w+)", source, re.M) if (ROOT / "tools/ops" / (m + ".py")).is_file()}
    keyed = {Path(rel).stem for rel in capi_split.KEY_BUILD + ur.AUDIT_STEPS if rel.endswith(".py")}
    # the walk and the machine's cores; the verify's data (no compile reads it); the target list (keyed by its answer,
    # `device code`); the family leaves (what is written from them is in the staged tree); the timing and order of the
    # compiles; the digests taken of a finished library; the judgement of a compile that has ended
    no_byte = {"capi_fanout_check", "verify_data", "release_targets", "member_leaves", "compile_sched", "built_bytes",
               "compile_outcome"}
    assert modules - keyed == no_byte, sorted((modules - keyed) ^ no_byte)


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
    # (lane w1462) a unit that did not compile is never counted as built
    assert "REUSE built=1 reused=1 of 3 (built: front; reused: beta; NOT COMPILED: alpha; from " in r.summary(["alpha"])


def test_a_moved_input_is_named_by_its_own_entry(tmp_path, column):
    tree, out1 = first_build(tmp_path)
    column["link"]["env SDKROOT"] = "/sdk"
    r = reuse(tree, tmp_path / "out2", out1)
    assert r.take(ROOTS) == ROOTS
    causes = (tmp_path / "out2" / "logs" / ur.CAUSES).read_text().splitlines()
    assert causes[0] == "CAUSE input link.env SDKROOT -> 3 libraries: alpha,beta,front"
    assert not any("input link.ld " in line or "core/" in line for line in causes)


def test_the_files_recorded_are_the_files_the_key_holds(tmp_path, monkeypatch):
    # audit w755a: what only a fast-only file imports is in no identical key, so it is named as no cause
    monkeypatch.setattr(capi_split, "identical_key_skip", lambda tree, mode, flags: frozenset({"core/alpha_fast.mojo"}))
    edits = {"capi__alpha": SOURCES["capi/alpha.mojo"] + "from core.alpha_fast import a\n",
             "core__alpha_fast": "from core.only_fast import b\n\n\ndef a():\n    pass\n"}
    one = facts(staged(tmp_path, "a", core__only_fast="def b():\n    pass\n", **edits))
    two = facts(staged(tmp_path, "b", core__only_fast="def b():\n    return\n", **edits))
    assert moved(one, two) == [] and set(one.closures["alpha"]) == {
        "capi/alpha.mojo", "core/shared.mojo", "core/alpha_only.mojo"}


def test_a_stopped_write_of_the_record_leaves_no_key_table(tmp_path, monkeypatch):
    # the key table is removed first and written last: a round stopped in between is never taken from
    tree, out1 = first_build(tmp_path)
    r = reuse(tree, out1, out1)
    r.take(ROOTS)
    write = ur._write

    def stopped(path, text):
        if path.name == ur.INPUTS:
            raise KeyboardInterrupt
        write(path, text)
    monkeypatch.setattr(ur, "_write", stopped)
    with pytest.raises(KeyboardInterrupt):
        r.record()
    assert not (out1 / ur.KEYS_TABLE).exists() and ur.read_keys(out1)[0] == {}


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
    # audit w755a: the sources a build writes are written first (a stale one would be keyed as it is), before the build
    assert text.index("bash tools/ops/write_build_sources.sh") < text.index("capi_split.py build --target host")
    assert "unset MACOSX_DEPLOYMENT_TARGET" in text  # as capi_build.sh, which the script does not go through
    assert "local-units-r" not in text.split("set -u", 1)[1] and "first-runs" not in text.split("set -u", 1)[1]
    # a red build runs no test; on a box the groups take the allocation's cores, a fixed count on the laptop only
    assert text.index('if [ "$BUILD_RC" != 0 ]') < text.index("capi_smoke function_smoke")
    assert "GROUPS_AT_ONCE=$CORES" in text and text.count("GROUPS_AT_ONCE=4") == 1


def test_the_round_script_takes_from_the_newest_round_of_its_own_checkout(tmp_path):
    # its loop, run over three rounds: the newest is another checkout's, whose libraries are never taken
    import os
    import re
    import subprocess
    text = (ROOT / "tools" / "ops" / "local_round.sh").read_text()
    loop = re.search(r'^if \[ -z "\$FROM" \]; then\n.*?^fi\n', text, re.M | re.S).group(0)
    for at, (name, checkout) in enumerate((("r1", "/w/mine"), ("r2", "/w/mine"), ("r3", "/w/other"))):
        out = tmp_path / ("local-units-" + name) / "out"
        out.mkdir(parents=True)
        (out / ur.KEYS_TABLE).write_text("x\n")
        ur._write(out / ur.INPUTS, json.dumps({"libraries": {"front": ur.by_name(
            {"runtime": checkout + "/.pixi/envs/default/lib"})}}, indent=1) + "\n")
        os.utime(out / ur.KEYS_TABLE, (1000 + at, 1000 + at))

    def chosen(checkout):
        got = subprocess.run(["bash", "-uc", loop + 'echo "$FROM"'], capture_output=True, text=True,
                             env={"PATH": "/usr/bin:/bin", "ROUNDS": str(tmp_path), "W": checkout, "FROM": ""})
        assert got.returncode == 0, got.stderr
        return got.stdout.strip()
    assert chosen("/w/mine") == str(tmp_path / "local-units-r2" / "out")
    assert chosen("/w/new") == str(tmp_path / "local-units-r3" / "out")  # none of its own: the planning tables only


def test_the_macos_link_names_every_library_by_rpath_and_its_consumers_find_it():
    # audit w755a: a program linked against the libraries carries an rpath to their directory (the install name is
    # @rpath/<file> since lane w755); the pack keeps the name, the smoke and the native checks link with the rpath
    source = (ROOT / "tools/ops/capi_split.py").read_text()
    assert '"-Xlinker", "-install_name", "-Xlinker", "@rpath/" + Path(out).name' in source
    for rel, words in {"tools/ops/local_round.sh": '-Wl,-rpath,"$D/out"',
                       "tools/ops/capi_smoke.sh": '-Wl,-rpath,"$PWD/build/capi"',
                       "tools/ops/native_testsuite.sh": "-Xlinker -rpath -Xlinker $LNK_DIR",
                       "tools/ops/native_fault_runner.py": "-Xlinker -rpath -Xlinker {q(str(lib))}",
                       "tools/ops/install_checks.sh": '-Wl,-rpath,"$LIB"',
                       "cpp/cmake/mojolearn_target.cmake": "LINKER:-rpath,${MOJOLEARN_LIB_DIR}",
                       "go/mojolearn/mojolearn_env.sh": "-Wl,-rpath,$_ml_lib",
                       "rust/mojolearn-sys/build.rs": "-Wl,-rpath,{}",
                       "tools/ops/capi_wheel.py": '(None, "@rpath/" + dst.name)'}.items():
        assert words in (ROOT / rel).read_text(), rel


# ---- the code key (lane w968; the reader's own cases are tools/tests/test_mojo_code.py)

COMMENTED = '# why it is shared\ndef shared():\n    """Shared by the front and alpha."""\n    pass  # nothing\n'


def test_a_comment_or_docstring_edit_moves_no_key_and_a_string_edit_moves_it(tmp_path):
    base = facts(staged(tmp_path, "a"))
    assert base.code and moved(base, facts(staged(tmp_path, "b", core__shared=COMMENTED))) == []
    text = 'def shared():\n    var s = "# data"\n'
    one = facts(staged(tmp_path, "c", core__shared=text))
    assert moved(base, one) == ["alpha", "front"]
    assert moved(one, facts(staged(tmp_path, "d", core__shared=text.replace("# data", "# other")))) == ["alpha", "front"]
    assert moved(one, facts(staged(tmp_path, "e", core__shared=text + "# a note\n"))) == []


def test_a_flag_that_compiles_line_numbers_in_keys_every_file_raw(tmp_path):
    flags = FLAGS + ["--debug-level", "full"]
    raw = ur.core_reach.raw_flags
    assert raw(flags) == "--debug-level" and raw(FLAGS) == ""
    assert raw(["-D", "ASSERT=all"]) == "ASSERT=all" and raw(["-g"]) == "-g"
    base = facts(staged(tmp_path, "a"), flags=flags)
    assert not base.code
    assert moved(base, facts(staged(tmp_path, "b", core__shared=COMMENTED), flags=flags)) == ["alpha", "front"]


def test_a_comment_edit_of_a_shared_file_takes_every_library_and_the_rows_carry_the_new_seam(tmp_path):
    tree1, out1 = first_build(tmp_path)
    tree2, out2 = staged(tmp_path, "tree2", core__shared=COMMENTED), tmp_path / "out2"
    r = reuse(tree2, out2, out1)
    assert r.facts.seams["alpha"] != facts(tree1).seams["alpha"]  # the raw seam moved with the comment
    assert r.take(ROOTS) == []
    rows, fronts = us.read_units(out2)
    assert {x["unit"]: x["seam"] for x in rows} == {n: r.facts.seams[n] for n in ("alpha", "beta")}
    assert fronts[r.front_file]["seams"] == r.facts.seams
    # a third build of the same tree takes from the second
    assert reuse(tree2, tmp_path / "out3", out2).take(ROOTS) == []


def test_a_row_that_is_not_the_one_its_build_recorded_is_not_taken(tmp_path):
    _tree1, out1 = first_build(tmp_path)
    rows, fronts = us.read_units(out1)
    for row in rows:
        if row["unit"] == "alpha":
            row["seam"] = "0" * 64
    us.write_units(out1, rows, fronts)
    r = reuse(staged(tmp_path, "tree2", core__shared=COMMENTED), tmp_path / "out2", out1)
    assert [n for n, _root in r.take(ROOTS)] == ["alpha"]
    assert r.why["alpha"] == "its seam with the front is not this tree's"


def test_every_store_reads_the_one_code_key(tmp_path):
    # lane w976a: this module's build key IS core_reach's, the one unit_store.py, the evidence keys and the release read
    tree = staged(tmp_path, "a")
    keys = ur.core_reach.keys_from_tree(tree, ROOTS, b"column" + repr(FLAGS).encode(), 1)
    got = facts(tree)
    for name, v in keys.items():
        store = us.fields_of(TARGET, MODE, name, v["key"], FLAGS, {"os": "test"})
        assert got.key[name] == bincache.key_of(dict(store, tool=ur.TOOL, compiler=COMPILER,
                                                     link={"ld": "ld 1", "lief": "1.0.0"}, map_row=ur.map_row(MAP, name),
                                                     runtime=str(capi_split.REPO / ".pixi/envs/default/lib")))
    source = (ROOT / "tools/ops/unit_reuse.py").read_text()
    assert "mojo_code" not in source.split('"""', 2)[2]  # no second reading of a file's code


def test_the_code_reader_is_in_no_librarys_key():
    assert "tools/ops/mojo_code.py" not in capi_split.KEY_BUILD  # its form words are in every digest it gives


def test_the_module_is_in_no_librarys_key():
    # it changes no compiled byte; were it keyed, an edit of it would rebuild every library
    assert "tools/ops/unit_reuse.py" not in capi_split.KEY_BUILD
    source = (ROOT / "tools/ops/capi_split.py").read_text()
    assert "reuse.take(roots)" in source and "reuse.record()" in source and "-install_name" in source
