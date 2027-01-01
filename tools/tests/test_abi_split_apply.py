# SPDX-License-Identifier: Apache-2.0
"""lane w1185 (2026-12-30): tools/ops/abi_split_apply.py, the switch that cuts the shared core files into topics, on a small
tree of its own, and what holds of this checkout before the switch and after it. Pure: nothing is compiled.

    python3 -m pytest -q tools/tests/test_abi_split_apply.py
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


TOOL = _load("abi_split_apply")
FILES = _load("abi_files")

ABI = '''# SPDX-License-Identifier: Apache-2.0
"""The old note: THE LIFETIME RULE."""
from core.words import WORD_A, WORD_B

#: the operation
comptime OP_FIT = 1
comptime OP_PREDICT = 2
#: `call.flags`: a sparse X
comptime X_CSR = 4


struct Call:
    var op: Int  # WORD_B is only named in this comment


def sparse_said(c: Call) -> Bool:
    """Whether OP_PREDICT is asked."""
    return c.op == WORD_A + X_CSR
'''
IO = '''# SPDX-License-Identifier: Apache-2.0
"""The slots."""
from core.member_abi import Call, X_CSR


def slot(c: Call) -> Int:
    return X_CSR
'''
USER = '''"""A family. from core.member_abi import OP_FIT is only said here
from core.member_abi import OP_FIT
"""
from core.member_abi import (  # what it takes (both)
    OP_FIT, X_CSR as SPARSE,
    WORD_A,  # through the old file
)
from core.member_device_io import slot


def f() -> Int:
    from core.member_abi import OP_PREDICT
    return OP_FIT + SPARSE + WORD_A + OP_PREDICT
'''
FACADE = '# SPDX-License-Identifier: Apache-2.0\n"""%s"""\n# THE FACADE\nfrom core.%s import (\n    %s,\n)\n'


@pytest.fixture
def tree(tmp_path, monkeypatch):
    for name in ("EDITS", "READS", "ADDED_IMPORTS", "FAULTS", "MORE_ORIGINS"):
        monkeypatch.setattr(TOOL, name, {})
    forms = tmp_path / "forms.txt"
    forms.write_text("# none\n")
    monkeypatch.setattr(TOOL, "FORMS", forms)
    root = tmp_path / "tree"
    for rel, text in {
            "src/core/member_abi.mojo": ABI, "src/core/member_device_io.mojo": IO, "src/fam/user.mojo": USER,
            "src/core/abi/abi_core.mojo": FACADE % ("Frozen.", "member_abi", "OP_FIT, OP_PREDICT, Call"),
            "src/core/abi/abi_sparse.mojo": FACADE % ("Sparse.", "member_abi", "X_CSR, sparse_said"),
            "src/core/io/io_core.mojo": FACADE % ("Slots.", "member_device_io", "slot"),
            "src/core/sabotage/slot_lost.patch":
                "--- a/core/member_device_io.mojo\n+++ b/core/member_device_io.mojo\n@@ -5,3 +5,3 @@\n \n"
                " def slot(c: Call) -> Int:\n-    return X_CSR\n+    return 0  # SABOTAGE\n",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_the_switch_cuts_each_name_into_its_topic_and_loses_none(tree):
    assert TOOL.main(["--check", "--root", str(tree)]) == 0
    assert (tree / "src/core/member_abi.mojo").read_text() == ABI  # --check writes nothing
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0
    core = (tree / "src/core/abi/abi_core.mojo").read_text()
    sparse = (tree / "src/core/abi/abi_sparse.mojo").read_text()
    assert "comptime OP_FIT = 1\ncomptime OP_PREDICT = 2\n" in core and "X_CSR" not in core
    assert "Frozen." in core and "THE LIFETIME RULE" in core and "FACADE" not in core
    assert "#: `call.flags`: a sparse X\ncomptime X_CSR = 4\n" in sparse  # with the comment above it
    # each file imports what its code uses: not what a comment or a docstring names
    assert "from core.abi.abi_core import Call\n" in sparse and "from core.words import WORD_A\n" in sparse
    assert "OP_PREDICT" not in sparse.replace("Whether OP_PREDICT", "") and "import" not in core.split('"""')[2]
    assert "comptime" not in (tree / "src/core/member_abi.mojo").read_text()


def test_an_importer_takes_each_name_from_the_file_that_defines_it(tree):
    TOOL.main(["--apply", "--root", str(tree)])
    user = (tree / "src/fam/user.mojo").read_text()
    got = {(s.indent, s.module, s.names) for s in TOOL.imports(user)}
    assert got == {("", "core.abi.abi_core", (("OP_FIT", ""),)), ("", "core.abi.abi_sparse", (("X_CSR", "SPARSE"),)),
                   ("", "core.words", (("WORD_A", ""),)), ("", "core.io.io_core", (("slot", ""),)),
                   ("    ", "core.abi.abi_core", (("OP_PREDICT", ""),))}
    assert "# what it takes (both)\n" in user and "# through the old file\n" in user
    assert user.startswith(USER[:USER.index("from core.member_abi import (")])  # the docstring is no import
    io = (tree / "src/core/io/io_core.mojo").read_text()
    assert "from core.abi.abi_sparse import X_CSR\n" in io and "member_abi" not in io


def test_it_is_applied_once(tree, capsys):
    TOOL.main(["--apply", "--root", str(tree)])
    before = {p: p.read_bytes() for p in tree.rglob("*") if p.is_file()}
    capsys.readouterr()
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0
    assert "0 importers" in capsys.readouterr().out
    assert before == {p: p.read_bytes() for p in tree.rglob("*") if p.is_file()}


def test_a_new_name_with_no_topic_is_refused(tree, capsys):
    path = tree / "src/core/member_abi.mojo"
    path.write_text(ABI + "\n\ncomptime NEW_BIT = 8\n")
    assert TOOL.main(["--apply", "--root", str(tree)]) == 1
    assert "UNPLACED NEW_BIT" in capsys.readouterr().out
    assert path.read_text().startswith(ABI)  # nothing written


def test_what_a_lane_added_to_a_placed_name_is_carried(tree):
    path = tree / "src/core/member_abi.mojo"
    path.write_text(ABI.replace("comptime X_CSR = 4\n", "comptime X_CSR = 16  # a lane's change\n"))
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0
    assert "comptime X_CSR = 16  # a lane's change\n" in (tree / "src/core/abi/abi_sparse.mojo").read_text()


def test_a_topic_the_frozen_file_would_import_is_refused(tree, capsys):
    path = tree / "src/core/member_abi.mojo"
    path.write_text(ABI.replace("    var op: Int", "    var op: Int\n    var x: Array[Int, X_CSR]"))
    assert TOOL.main(["--check", "--root", str(tree)]) == 1
    assert "abi_core.mojo would import the topic core.abi.abi_sparse" in capsys.readouterr().out


def test_a_fault_patch_follows_its_line(tree):
    TOOL.main(["--apply", "--root", str(tree)])
    head, files = TOOL.sections((tree / "src/core/sabotage/slot_lost.patch").read_text())
    assert [f.path for f in files] == ["core/io/io_core.mojo"]
    body = files[0].hunks[0][1]
    assert "-    return X_CSR" in body and "+    return 0  # SABOTAGE" in body
    text = (tree / "src/core/io/io_core.mojo").read_text()
    assert "return 0  # SABOTAGE" in TOOL.patched(text, files[0].hunks)


# ---- audit w1185a: a file's parts, the host door's callers, what the tool refuses to read, what it never writes

DOOR = '''# SPDX-License-Identifier: Apache-2.0
"""The door."""
from core.member_abi import Call
from core.words import WORD_A

#: a layout word
comptime LAYOUT_MAJOR = 256


# THE OTHER HALF is elsewhere
from core.make import (
    made,
)


def cast(c: Call) -> Int:
    """The cast."""
# a comment at the margin, inside the body
    return c.op + LAYOUT_MAJOR + WORD_A


# ---- the fit


def door_fit(c: Call) -> Int:
    return cast(c) + made()


def door_sized(c: Call) -> Int:
    return _private(c)


def _private(c: Call) -> Int:
    return 0
'''
CAST = "src/core/member_host_cast.mojo"
CALLER = "from core.member_host_door import door_fit, cast, made, door_sized\n\n\ndef g(c) -> Int:\n    return door_fit(c)\n"
FRONT = "from core.member_host_door import door_fit, cast\n"


@pytest.fixture
def door_tree(tree, monkeypatch):
    monkeypatch.setattr(TOOL, "PARTS", {TOOL.DOOR: (CAST,)})
    monkeypatch.setattr(TOOL, "DOOR_DIRECT", (TOOL.CAPI, *TOOL.API_FILES, CAST))
    for rel, text in {
            TOOL.DOOR: DOOR,
            CAST: FACADE % ("The cast, without the door.", "member_host_door", "LAYOUT_MAJOR, cast"),
            "src/core/host_door_api.mojo": '"""The bodies, handed on."""\nfrom core.member_host_door import door_fit\n',
            "src/fam/caller.mojo": CALLER,
            TOOL.CAPI: FRONT,
    }.items():
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text(text)
    return tree


def _bound(text):
    return {(s.module, s.names) for s in TOOL.imports(text)}


def test_a_definition_keeps_its_own_lines_and_leaves_the_files(tmp_path):
    head, defs = TOOL.blocks(DOOR)
    by_name = {b.name: b for b in defs}
    # the layout word is its comment and its line: the note and the import after it are the file's
    assert TOOL.own_count(by_name["LAYOUT_MAJOR"].lines) == 2
    cast = by_name["cast"].lines
    own = cast[:TOOL.own_count(cast)]
    assert own[-1] == "    return c.op + LAYOUT_MAJOR + WORD_A" and "# a comment at the margin, inside the body" in own
    assert "# ---- the fit" in cast and "# ---- the fit" not in own
    # a statement over several lines is one statement, whatever its closing bracket's column
    assert TOOL.own_count(("comptime T = (", "    1,", ")", "", "# next")) == 3


def test_a_part_is_cut_out_and_the_file_imports_back_what_it_uses(door_tree):
    assert TOOL.main(["--apply", "--root", str(door_tree)]) == 0
    door = (door_tree / TOOL.DOOR).read_text()
    cast = (door_tree / CAST).read_text()
    assert "comptime LAYOUT_MAJOR" not in door and "def cast" not in door
    assert "# THE OTHER HALF is elsewhere\nfrom core.make import (\n    made,\n)\n" in door and "# ---- the fit\n" in door
    assert ("core.member_host_cast", (("cast", ""),)) in _bound(door)  # what it still calls, and not the word it does not
    assert "#: a layout word\ncomptime LAYOUT_MAJOR = 256\n" in cast and "\n\n\ndef cast(c: Call) -> Int:\n" in cast
    assert "# a comment at the margin, inside the body\n    return c.op + LAYOUT_MAJOR + WORD_A\n" in cast
    assert "THE OTHER HALF" not in cast and "the fit" not in cast and "FACADE" not in cast and "member_host_door" not in cast
    assert _bound(cast) == {("core.abi.abi_core", (("Call", ""),)), ("core.words", (("WORD_A", ""),))}
    assert "The cast, without the door." in cast


def test_a_caller_takes_a_door_body_from_the_file_that_hands_it_on_and_the_front_does_not(door_tree):
    TOOL.main(["--apply", "--root", str(door_tree)])
    caller = (door_tree / "src/fam/caller.mojo").read_text()
    assert _bound(caller) == {("core.host_door_api", (("door_fit", ""),)), ("core.member_host_cast", (("cast", ""),)),
                              ("core.make", (("made", ""),)), ("core.member_host_door", (("door_sized", ""),))}
    assert caller.endswith("def g(c) -> Int:\n    return door_fit(c)\n")  # no call site changes
    front = (door_tree / TOOL.CAPI).read_text()
    assert _bound(front) == {("core.member_host_door", (("door_fit", ""),)), ("core.member_host_cast", (("cast", ""),))}
    # the file that hands the bodies on keeps importing the door
    assert "from core.member_host_door import door_fit\n" in (door_tree / "src/core/host_door_api.mojo").read_text()


def test_the_parts_and_the_callers_are_applied_once(door_tree, capsys):
    TOOL.main(["--apply", "--root", str(door_tree)])
    before = {p: p.read_bytes() for p in door_tree.rglob("*") if p.is_file()}
    capsys.readouterr()
    assert TOOL.main(["--apply", "--root", str(door_tree)]) == 0
    assert "0 importers" in capsys.readouterr().out
    assert before == {p: p.read_bytes() for p in door_tree.rglob("*") if p.is_file()}


def test_a_part_that_needs_what_the_file_keeps_is_refused(door_tree, capsys):
    (door_tree / CAST).write_text(FACADE % ("The cast.", "member_host_door", "LAYOUT_MAJOR, cast, door_sized"))
    assert TOOL.main(["--check", "--root", str(door_tree)]) == 1
    said = capsys.readouterr().out
    assert "door_sized uses _private, which stays in src/core/member_host_door.mojo" in said
    assert (door_tree / TOOL.DOOR).read_text() == DOOR  # nothing written


def test_a_name_two_parts_take_or_no_file_defines_is_refused(door_tree, capsys, monkeypatch):
    other = "src/core/member_held_out.mojo"
    monkeypatch.setattr(TOOL, "PARTS", {TOOL.DOOR: (CAST, other)})
    (door_tree / other).write_text(FACADE % ("Twice.", "member_host_door", "cast, gone"))
    assert TOOL.main(["--check", "--root", str(door_tree)]) == 1
    said = capsys.readouterr().out
    assert "cast is placed twice" in said and "hands on gone, which src/core/member_host_door.mojo does not define" in said


def test_a_fault_in_a_part_follows_it(door_tree):
    patch = door_tree / "src/core/sabotage/cast_lost.patch"
    patch.write_text("--- a/core/member_host_door.mojo\n+++ b/core/member_host_door.mojo\n@@ -17,3 +17,3 @@\n"
                     "     \"\"\"The cast.\"\"\"\n # a comment at the margin, inside the body\n"
                     "-    return c.op + LAYOUT_MAJOR + WORD_A\n+    return 0  # SABOTAGE\n")
    assert TOOL.main(["--apply", "--root", str(door_tree)]) == 0
    _head, files = TOOL.sections(patch.read_text())
    assert [f.path for f in files] == ["core/member_host_cast.mojo"]
    assert "return 0  # SABOTAGE" in TOOL.patched((door_tree / CAST).read_text(), files[0].hunks)


def test_a_text_that_never_closes_is_refused_and_a_comment_opens_none(tree, capsys):
    path = tree / "src/fam/odd.mojo"
    path.write_text('x = 1  # see """\nfrom core.member_abi import OP_FIT\n')
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0
    assert path.read_text() == 'x = 1  # see """\nfrom core.abi.abi_core import OP_FIT\n'  # the comment opened no text


def test_an_unclosed_text_or_import_stops_the_switch(tree, capsys):
    (tree / "src/fam/open.mojo").write_text('from core.member_abi import OP_FIT\nx = """never closed\n')
    (tree / "src/fam/list.mojo").write_text("from core.member_abi import (\n    OP_FIT,\n")
    assert TOOL.main(["--apply", "--root", str(tree)]) == 1
    said = capsys.readouterr().out
    assert "src/fam/open.mojo: a text in triple quotes is never closed" in said
    assert "src/fam/list.mojo: an import of core.member_abi is never closed" in said
    assert (tree / "src/core/member_abi.mojo").read_text() == ABI  # nothing written


def test_the_permanent_record_is_never_written(tree):
    kept = tree / "experiments/removed/OLD_ARM.mojo"
    kept.parent.mkdir(parents=True)
    kept.write_text("from core.member_abi import OP_FIT\n")
    assert TOOL.protected("experiments/removed/OLD_ARM.mojo") and TOOL.protected("docs/TOMBSTONES.md")
    assert not TOOL.protected("src/core/member_abi.mojo")
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0
    assert kept.read_text() == "from core.member_abi import OP_FIT\n"


def test_the_state_tables_slot_moves_with_every_mention_of_its_name(tree):
    entry = tree / TOOL.SLOT_FILE
    entry.write_text('"""One declaration of the slot `MojolearnMemberStateTableV7`."""\n'
                     'comptime _TABLE = SharedSlot[MemberStateTable, "MojolearnMemberStateTableV7", 7]  # V7 (why)\n')
    readme = tree / "src/capi/README.md"
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text("the state table (`MojolearnMemberStateTableV7`)\n")
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0
    text = entry.read_text()
    assert '"MojolearnMemberStateTableV8", 8]  # V8 (lane w1185: ' in text and "V7 (why)" in text
    assert "`MojolearnMemberStateTableV8`" in text and "MojolearnMemberStateTableV7" not in text
    assert readme.read_text() == "the state table (`MojolearnMemberStateTableV8`)\n"
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0 and entry.read_text() == text  # once


def test_the_door_callers_data_holds_of_this_checkout():
    """The files that hand the door's bodies on name only what the door defines, each once; the parts' facades too; and
    the front's entry answers every operation the table names."""
    tree = TOOL.Tree(ROOT)
    door = tree.text(TOOL.DOOR)
    defined = {b.name for b in TOOL.blocks(door)[1]}
    handed = [n for rel in TOOL.API_FILES for s in TOOL.imports(tree.text(rel)) if s.module == "core.member_host_door"
              for n, _a in s.names]
    parts = [n for rel in TOOL.PARTS[TOOL.DOOR] for s in TOOL.imports(tree.text(rel))
             if s.module == "core.member_host_door" for n, _a in s.names]
    if handed or parts:  # (before the switch: after it the parts hold their definitions and the door imports them)
        assert len(handed) == len(set(handed)) and len(parts) == len(set(parts)) and not set(handed) & set(parts)
        missing = (set(handed) | set(parts)) - defined
        assert not missing or not parts, missing
    words = tree.text("src/core/host_door_words.mojo")
    entry = tree.text("src/core/host_door_entry.mojo")
    import re
    operations = re.findall(r"^comptime (HOST_DOOR_(?!LATE_KEY|OPERATIONS)\w+) = (\d+)$", words, re.M)
    assert [int(n) for _name, n in operations] == list(range(1, len(operations) + 1))
    assert "comptime HOST_DOOR_OPERATIONS = %d\n" % (len(operations) + 1) in words
    split = "".join(tree.text("src/capi/split/front/core/%s" % f) for f in ("host_door_api.mojo", "host_door_make_api.mojo"))
    for name, _n in operations:
        assert "operation == %s" % name in entry, name
        assert len(re.findall(r"\b%s\b" % name, split)) >= 2, name  # imported, and asked by a wrapper
    # a body's wrapper has the body's own signature (its parameters and their order), so that an import line is all a
    # caller changes
    for rel in TOOL.API_FILES:
        single = [n for s in TOOL.imports(tree.text(rel)) if s.module == "core.member_host_door" for n, _a in s.names]
        form = tree.text("src/capi/split/front/core/" + rel.rsplit("/", 1)[1])
        for name in single:
            if name not in defined:
                continue
            want = re.search(r"^def %s\(([\s\S]*?)\) raises" % name, door, re.M).group(1)
            got = re.search(r"^def %s\(([\s\S]*?)\) raises" % name, form, re.M)
            assert got and re.sub(r"\s+", " ", got.group(1)) == re.sub(r"\s+", " ", want), name


def test_the_host_doors_late_key_is_no_other_entrys():
    """The keys of the late-bound slot that name no family (core/member_late_entry.mojo) are one number each."""
    import re
    keys = {}
    for path in sorted((ROOT / "src" / "core").glob("*.mojo")):
        for name, value in re.findall(r"^comptime (\w*LATE_KEY) = (-\d+)$", path.read_text(), re.M):
            assert value not in keys, (name, keys[value])
            keys[value] = name
    assert keys.get("-1010") == "HOSTDOOR_LATE_KEY"


GUARD_HEAD = 'from std.sys.compile import is_defined\n\n\ndef _check_configuration() -> Bool:\n'


def _guard(body, const):
    return (GUARD_HEAD + "".join("    " + line + "\n" for line in body)
            + "    return True\n\n\ncomptime %s = _check_configuration()\n" % const)


def test_a_familys_refusal_moves_under_the_comments_that_headed_it(tree, monkeypatch, tmp_path):
    listed = tmp_path / "guards.txt"
    listed.write_text("# family: defines\nprep: P_ONE P_TWO\ntrees: T_ONE\n")
    monkeypatch.setattr(TOOL, "GUARDS", listed)
    monkeypatch.setattr(TOOL, "NEW_GUARDS", {"prep": "the preprocessing code"})
    p_one = 'comptime assert not is_defined["MOJOLEARN_P_ONE"](), "removed: P_ONE"'
    shared = 'comptime assert not is_defined["MOJOLEARN_SHARED"](), "removed: SHARED"'
    t_one = 'comptime assert not (is_defined["MOJOLEARN_T_ONE"]() or is_defined["MOJOLEARN_T_OLD"]()), "removed: T_ONE"'
    p_two = 'comptime assert not is_defined["MOJOLEARN_P_TWO"](), "removed: P_TWO"'
    t_zero = 'comptime assert not is_defined["MOJOLEARN_T_ZERO"](), "removed: T_ZERO"'
    tomb = ['# TOMBSTONE: MOJOLEARN_T_ONE (LOSER) deleted; code recoverable at abc^.',
            '# Restore: git apply experiments/removed/MOJOLEARN_T_ONE.patch']
    core = tree / "src/core"
    (core / "experiment_guards_base.mojo").write_text(_guard(
        ['# Lane x: header of a batch', p_one, shared, *tomb, t_one, '# Lane y: all of it moves', p_two,
         '# a note that heads nothing'], "BASE_GUARDS_OK"))
    (core / "experiment_guards_trees.mojo").write_text(_guard([t_zero], "TREES_GUARDS_OK"))
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0
    # the base keeps what stays, under its header, and the note that heads nothing; a header whose refusals all moved goes
    assert (core / "experiment_guards_base.mojo").read_text() == _guard(
        ['# Lane x: header of a batch', shared, '# a note that heads nothing'], "BASE_GUARDS_OK")
    # an existing family module: the refusal with its TOMBSTONE and Restore lines, byte for byte, after a note
    assert (core / "experiment_guards_trees.mojo").read_text() == _guard(
        [t_zero, TOOL.GUARD_NOTE.strip(), *tomb, t_one], "TREES_GUARDS_OK")
    # a new family module: each refusal under the comments that headed it (a header of several families is carried)
    prep = (core / "experiment_guards_prep.mojo").read_text()
    assert ("def _check_configuration() -> Bool:\n    # Lane x: header of a batch\n    %s\n    # Lane y: all of it moves\n"
            "    %s\n    return True\n\n\ncomptime PREP_GUARDS_OK = _check_configuration()\n" % (p_one, p_two)) in prep
    before = {p: p.read_bytes() for p in tree.rglob("*") if p.is_file()}
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0  # once
    assert before == {p: p.read_bytes() for p in tree.rglob("*") if p.is_file()}


def test_a_moved_refusal_stands_where_the_pre_split_file_had_it():
    body = ["    # H1", "    A", "    # H2", "    B"]
    order = {"    A": 5, "    # G": 6, "    X": 7, "    B": 9}
    assert TOOL.guard_placed(body, ["    # G", "    X"], order, note=True) == [
        "    # H1", "    A", TOOL.GUARD_NOTE, "    # G", "    X", "    # H2", "    B"]
    # one added after the split is not judged: at the end; and so is every one where the pre-split file is not known
    assert TOOL.guard_placed(body, ["    NEW"], order, note=False) == body + ["    NEW"]
    assert TOOL.guard_placed(body, ["    X"], None, note=False) == body + ["    X"]


def test_an_edit_finds_its_place_once_or_is_there(monkeypatch):
    monkeypatch.setattr(TOOL, "EDITS", {"a": [("x\n", "x\ny\n")]})
    problems = []
    once = TOOL.edited("a", "x\n", problems)
    assert once == "x\ny\n" and TOOL.edited("a", once, problems) == once and not problems
    TOOL.edited("a", "x\nx\n", problems)
    TOOL.edited("a", "", problems)
    assert len(problems) == 2


def test_the_reads_words_are_defined_and_each_line_says_them():
    leaf = (ROOT / "src/core/abi/abi_reads.mojo").read_text()
    defined = {b.name for b in TOOL.blocks(leaf)[1]}
    assert not TOOL.imports(leaf)
    for rel, words in TOOL.READS.items():
        assert (ROOT / rel).is_file() and set(TOOL.reads_value(words)[1]) <= defined, rel
    assert TOOL.reads_line("WIDE QUERY:8") == (
        "        call[].reads = MEMBER_READS_WIDE | (9 << MEMBER_READS_QUERY_SHIFT)\n")
    for added in TOOL.ADDED_IMPORTS.values():
        for module, names in added:
            text = (ROOT / "src" / (module.replace(".", "/") + ".mojo")).read_text()
            assert set(names) <= {b.name for b in TOOL.blocks(text)[1]}, module


def test_each_reads_word_is_a_bit_of_its_own_below_the_query():
    """lane w1208: two words on one bit would give a family the other's row."""
    import re
    leaf = (ROOT / "src/core/abi/abi_reads.mojo").read_text()
    words = {n: int(v) for n, v in re.findall(r"^comptime MEMBER_READS_(\w+) = (\d+)$", leaf, re.M)}
    shift = words.pop("QUERY_SHIFT")
    assert sorted(words.values()) == [1 << k for k in range(len(words))] and len(words) <= shift
    used = {w for row in TOOL.READS.values() for w in row.split() if not w.startswith("QUERY:")}
    assert used == set(words)  # (a word no family says is a row lost, or one to delete)


#: the families the member files of the four words below answer for (the route rows of each unit; a family of several files:
#: ForecastX), by core/member_families.mojo's names
FAMILIES_OF = {
    "src/glm/linear_member.mojo": "LINEAR", "src/x_linear/linext_member.mojo": "LINEAR_EXT",
    "src/x_linear/xlinear_member.mojo": "XLINEAR", "src/decomposition/pls_member.mojo": "PLS",
    "src/gbdt/gbdt_member.mojo": "GBDT", "src/ensemble/forest_member_run.mojo": "FOREST EXTRA_TREES TREE",
    "src/x_prep/dummy_member.mojo": "DUMMY", "src/kernel_methods/kernel_ridge_member.mojo": "KERNEL_RIDGE",
    "src/tsa/forecast_member.mojo": "FORECAST", "src/sequence/forecast_seq_member.mojo": "FORECAST_SEQ",
    "src/training/mlp_member.mojo": "MLP", "src/tsa/forecast_x_member.mojo": "FORECAST_X",
    "src/tsa/prophet_member_form.mojo": "FORECAST_X", "src/tsa/autoarima_member.mojo": "FORECAST_X",
    "src/gaussian_process/gp_member.mojo": "GP", "src/sequence/sequential_member.mojo": "NN_SEQUENTIAL",
    "src/x_prep/prep_member.mojo": "PREP", "src/survx/survx_member.mojo": "SURVX",
    "src/spectral/spectral_member.mojo": "SPECTRAL", "src/cluster/xneighbors_member.mojo": "XNEIGHBORS",
    "src/hierarchy/hierarchy_member.mojo": "HIERARCHY", "src/dbscan/density_member.mojo": "DENSITY",
    "src/x_cluster/xcluster_member.mojo": "XCLUSTER", "src/hdbscan/hdbscan_member.mojo": "HDBSCAN",
    "src/cluster/graph_member.mojo": "GRAPH", "src/cluster/kmeans_member.mojo": "KMEANS",
    "src/mixture/mixture_member.mojo": "MIXTURE", "src/isolation_forest/isolation_forest_member.mojo": "ISOLATION_FOREST",
}


@pytest.mark.parametrize("word, rel, function, dtype", [
    ("Y_COLUMNS", "src/core/member_y_columns.mojo", "member_targets_wide", ""),
    ("LABEL_COLUMNS", "src/core/member_y_columns.mojo", "member_codes_wide", ""),
    ("FIT_LABELS", "src/core/device_array_rule.mojo", "member_fit_labels_there", "MEMBER_I32"),
    ("FIT_MARKS", "src/core/device_array_rule.mojo", "member_fit_labels_there", "MEMBER_I64"),
])
def test_a_list_a_composition_asks_names_the_families_that_say_the_word(word, rel, function, dtype):
    """lane w1208: a search asks its candidates, and a Pipeline its last step, by the family's number (no state is made yet);
    a fit and a session ask the state's own word. One answer: a family in one and not in the other is refused here. Read
    from what the member files say once the switch wrote it, from READS before."""
    import re
    said = set()
    for path in TOOL.READS:
        text = (ROOT / path).read_text()
        line = re.search(r"^        call\[\]\.reads = (.*)$", text, re.M)
        words = re.findall(r"MEMBER_READS_(\w+)", line.group(1)) if line else TOOL.READS[path].split()
        if word in words:
            said |= set(FAMILIES_OF[path].split())
    body = next(b for b in TOOL.blocks((ROOT / rel).read_text())[1] if b.name == function)
    lines = body.lines[:TOOL.own_count(body.lines)]
    if dtype == "MEMBER_I64":  # (the line under its test, and the rest for int32)
        at = next(i for i, x in enumerate(lines) if "if dtype == MEMBER_I64:" in x)
        lines = lines[at + 1:at + 2]
    elif dtype:
        lines = lines[next(i for i, x in enumerate(lines) if "return dtype == MEMBER_I32" in x):]
    listed = {w[len("MEMBER_FAMILY_"):] for w in TOOL.words_of(TOOL.Block("", 0, tuple(lines)))
              if w.startswith("MEMBER_FAMILY_")}
    assert listed == said and listed


def _edited(rel, problems):
    """This checkout's file REL after the tool's edits (before the switch, or after it, where they change nothing)."""
    tree = TOOL.Tree(ROOT)
    parts = "".join(tree.text(r) for r in TOOL.PARTS.get(rel, ()) if tree.has(r))
    return TOOL.edited(rel, tree.text(rel), problems, elsewhere=parts)


def test_the_entry_is_published_before_the_first_thing_a_caller_can_ask():
    """audit w1185aa: a caller that made no handshake may begin with a raw construction, a load or a function by number: each
    publishes the host door's entry above the call that needs it."""
    problems = []
    lines = _edited(TOOL.CAPI, problems).split("\n")
    assert not problems, problems
    for call, times, above in (("_put(state, member_state_new(", 1, "host_door_publish()"),
                               ("member_state_publish_loads()", 3, "host_door_publish()"),
                               # (lane w1351: the call over the plan read once; lane w1410: a function's first call)
                               ("handle = function_run_planned(", 1, "_function_door_first(planned)"),
                               ("function_plan_door_set(planned)", 1, "host_door_publish()")):
        at = [i for i, line in enumerate(lines) if line.strip().startswith(call)]
        assert len(at) == times, call
        assert all(lines[i - 1].strip().startswith(above) for i in at), call


@pytest.mark.parametrize("rel", sorted(set(TOOL.EDITS) | set(TOOL.READS)))
def test_every_edit_finds_its_place_in_this_checkout(rel):
    """lane w1208: a lane that changes a line the switch edits is told by this test, not by the switch's day."""
    if rel in TOOL.HUBS and TOOL.is_split(TOOL.Tree(ROOT), rel):
        return  # (after the switch its definitions, edited, are the topic files')
    problems = []
    once = _edited(rel, problems)
    assert not problems, problems
    parts = "".join((ROOT / r).read_text() for r in TOOL.PARTS.get(rel, ()))
    assert TOOL.edited(rel, once, problems, elsewhere=parts) == once and not problems


def test_a_form_takes_what_the_function_it_replaces_takes(tree, capsys):
    """lane w1208: member_handoff_label_codes gained a parameter after its form was written: the switch would have dropped it."""
    (tree / "src/core/sabotage/slot_lost.patch").unlink()  # (its line is the old function's own)
    io = tree / "src/core/member_device_io.mojo"
    io.write_text(IO.replace("def slot(c: Call) -> Int:", "def slot(c: Call,\n         wide: Bool = False) -> Int:"))
    TOOL.FORMS.write_text("# forms\n\n\ndef slot(c: Call) -> Int:\n    return X_CSR + 0\n")
    assert TOOL.main(["--check", "--root", str(tree)]) == 1
    assert "FORM slot: src/core/member_device_io.mojo now takes or answers something else" in capsys.readouterr().out
    # (the same parameters on one line are the same)
    TOOL.FORMS.write_text("# forms\n\n\ndef slot(c: Call, wide: Bool = False) -> Int:  # one\n    return X_CSR + 0\n")
    assert TOOL.main(["--apply", "--root", str(tree)]) == 0
    assert "    return X_CSR + 0\n" in (tree / "src/core/io/io_core.mojo").read_text()


def test_the_forms_of_this_checkout_take_what_the_functions_take():
    found = {b.name: b for rel in [TOOL.IO, *TOOL.topic_files(TOOL.Tree(ROOT), TOOL.IO)]
             for b in TOOL.blocks((ROOT / rel).read_text())[1]}
    for form in TOOL.blocks(TOOL.FORMS.read_text())[1]:
        assert TOOL.signature(form) == TOOL.signature(found[form.name]), form.name


def test_every_stated_fault_finds_its_line_in_the_edited_file():
    """audit w1185aa: the line a stated fault changes stands once in its file after the edits, and its patch is there."""
    for patch, (target, lines) in TOOL.FAULTS.items():
        problems = []
        text = _edited(target, problems)
        assert (ROOT / patch).is_file() and not problems, (patch, problems)
        for line, faulty in lines:
            assert text.count(line) == 1 and faulty.endswith("\n") and "SABOTAGE" in faulty, (patch, line)


def test_an_import_is_added_to_a_file_that_has_none():
    text = '"""A leaf."""\n\n#: a word\ncomptime A = 1\n'
    new = TOOL.with_import(text, "core.words", ["B"])
    assert new == '"""A leaf."""\n\nfrom core.words import B\n\n\n#: a word\ncomptime A = 1\n'
    assert TOOL.with_import(new, "core.words", ["B"]) == new
    assert TOOL.with_import('"""A note."""\n', "core.words", ["B"]).startswith('"""A note."""\nfrom core.words import B\n')


def test_an_edit_that_drops_an_import_is_refused(door_tree, capsys, monkeypatch):
    # an edit may take away the names its own OLD text imports, and no other
    monkeypatch.setattr(TOOL, "EDITS", {"src/fam/user.mojo": [
        ("from core.member_device_io import slot\n", "from core.words import WORD_B\n")]})
    assert TOOL.main(["--check", "--root", str(door_tree)]) == 0
    monkeypatch.setattr(TOOL, "EDITS", {"src/fam/user.mojo": [("    WORD_A,  # through the old file\n", "    # (taken out)\n")]})
    capsys.readouterr()
    assert TOOL.main(["--check", "--root", str(door_tree)]) == 1
    assert "LOST src/fam/user.mojo" in capsys.readouterr().out


def test_every_listed_refusal_is_in_a_guard_file():
    text = "".join(p.read_text() for p in sorted((ROOT / "src/core").glob("experiment_guards_*.mojo")))
    for define in TOOL.guard_families():
        assert 'is_defined["MOJOLEARN_%s"]' % define in text, define


def test_the_interface_is_read_whole_and_defines_no_number_twice():
    import re
    names = re.findall(r"^comptime (MEMBER_\w+) =", FILES.abi_text(ROOT / "src"), re.M)
    assert "MEMBER_OP_FIT" in names and "MEMBER_X_COO" in names and len(names) == len(set(names))
