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
    for name in ("EDITS", "READS", "GONE", "ADDED_IMPORTS", "FAULTS", "MORE_ORIGINS"):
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
    for _module, names in TOOL.ADDED_IMPORTS.values():
        assert set(names) <= defined


def test_every_listed_refusal_is_in_a_guard_file():
    text = "".join(p.read_text() for p in sorted((ROOT / "src/core").glob("experiment_guards_*.mojo")))
    for define in TOOL.guard_families():
        assert 'is_defined["MOJOLEARN_%s"]' % define in text, define


def test_the_interface_is_read_whole_and_defines_no_number_twice():
    import re
    names = re.findall(r"^comptime (MEMBER_\w+) =", FILES.abi_text(ROOT / "src"), re.M)
    assert "MEMBER_OP_FIT" in names and "MEMBER_X_COO" in names and len(names) == len(set(names))
