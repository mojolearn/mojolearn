# SPDX-License-Identifier: Apache-2.0
"""tools/ops/getitem_rewrite.py: `p[i]` on a pointer becomes `p[unsafe_offset=i]` where a build log says so. Every test
writes a small tree and the log a compiler would print for it; nothing of the repository is read or compiled."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "ops"))
import getitem_rewrite as GR  # noqa: E402

SAID = "%s:%d:%d: warning: positional `__getitem__` is deprecated, use `unsafe_offset=` instead\n%s\n%s^\n"

BODY = '''"""A module: `p[0]` in its docstring stays."""


def fill(p: MutPointer[Int32, MutAnyOrigin], n: List[Int]):
    var q = p
    p[0] = Int32(n[0])  # p[0] of a comment stays
    p[n[1]] = q[p[2]]
    q[
        # which one
        n[2]
    ] = p[3] if p[4] else 0


def other(p: List[Int]) -> Int:
    return p[0]
'''


def site(rel, text, line, needle, nth=0):
    """The warning on the bracket that ends the nth `needle` of `line` (from one)."""
    row = text.split("\n")[line - 1]
    at = -1
    for _ in range(nth + 1):
        at = row.index(needle, at + 1)
    column = at + len(needle)
    return SAID % (rel, line, column, row, " " * (column - 1))


def warnings_of(text, rel="./fam/a.mojo"):
    """What the compiler prints for BODY: every subscript of the pointers p and q in `fill`, none of a list's."""
    return "".join((site(rel, text, 6, "p["), site(rel, text, 7, "p["), site(rel, text, 7, "p[", 1),
                    site(rel, text, 7, "q["), site(rel, text, 8, "q["), site(rel, text, 11, "p["),
                    site(rel, text, 11, "p[", 1)))


@pytest.fixture
def tree(tmp_path):
    def make(files, log):
        for rel, text in files.items():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(text)
        (tmp_path / "logs").mkdir(exist_ok=True)
        (tmp_path / "logs" / "unit.log").write_text(log)
        return tmp_path
    return make


def run(root, *more, jobs="2"):
    return GR.main(["--root", str(root), "--log", str(root / "logs"), "--jobs", jobs, *more])


def test_the_rewrite_and_a_second_pass(tree, capsys):
    root = tree({"src/fam/a.mojo": BODY}, warnings_of(BODY))
    assert run(root) == 0
    assert (root / "src/fam/a.mojo").read_text() == BODY  # counted only
    assert "GETITEM DIR src/fam 7" in capsys.readouterr().out
    assert run(root, "--write") == 0
    now = (root / "src/fam/a.mojo").read_text()
    assert now == '''"""A module: `p[0]` in its docstring stays."""


def fill(p: MutPointer[Int32, MutAnyOrigin], n: List[Int]):
    var q = p
    p[unsafe_offset=0] = Int32(n[0])  # p[0] of a comment stays
    p[unsafe_offset=n[1]] = q[unsafe_offset=p[unsafe_offset=2]]
    q[
        # which one
        unsafe_offset=n[2]
    ] = p[unsafe_offset=3] if p[unsafe_offset=4] else 0


def other(p: List[Int]) -> Int:
    return p[0]
'''
    capsys.readouterr()
    assert run(root, "--write") == 0  # the same logs again: every place is found and none changes
    assert (root / "src/fam/a.mojo").read_text() == now
    assert "files=0 places=0 already=7 refused=0" in capsys.readouterr().out


@pytest.mark.parametrize("line, needle, why", [
    ("    var a = p[]", "p[", "an empty subscript"),
    ("    var a = p[1:2]", "p[", "a slice"),
    ("    var a = p[1, 2]", "p[", "more than one index"),
    ("    var a = p[byte=1]", "p[", "the index is another keyword"),
    ("    var a = [1, 2]", "= [", "the bracket does not follow a value"),
    ("    return[1]", "return[", "the bracket follows a keyword"),
    ("    var a = p[(1, 2]", "p[", "the brackets do not match"),
    ("    var a = \"p[0]\"", "p[", "no subscript there"),
    ("    var a = 1  # p[0]", "p[", "no subscript there"),
])
def test_what_is_refused(tree, capsys, line, needle, why):
    text = "def f():\n%s\n" % line
    root = tree({"src/fam/a.mojo": text}, site("./fam/a.mojo", text, 2, needle))
    assert run(root, "--write") == 1
    assert (root / "src/fam/a.mojo").read_text() == text
    assert "GETITEM REFUSED src/fam/a.mojo:2:%d %s |" % (line.index(needle) + len(needle), why) in capsys.readouterr().out


@pytest.mark.parametrize("index", ["i == 1", "i <= 1", "i != 1", "f(1, 2)", "g[1:2]", "d[a, b]", "1 if i else 0", "Int(x=1)"])
def test_indexes_that_are_one_value(index):
    text = ("p[%s]" % index).encode()
    first, why = GR.subscript(text, GR.code_mask(text), 1)
    assert (first, why) == (2, "")
    assert GR.insert(text, [first]) == b"p[unsafe_offset=" + index.encode() + b"]"


def test_a_log_of_another_tree_is_refused(tree, capsys):
    text = "def f():\n    p[0] = 1\n"
    log = site("./fam/a.mojo", text, 2, "p[")
    root = tree({"src/fam/a.mojo": text.replace("= 1", "= 2")}, log)
    assert run(root, "--write") == 1
    assert (root / "src/fam/a.mojo").read_text().endswith("p[0] = 2\n")
    assert "the line is not the one the log shows" in capsys.readouterr().out
    root = tree({"src/fam/a.mojo": "def f():"}, log)
    assert run(root, "--write") == 1
    assert "the file has no such line" in capsys.readouterr().out


def test_the_logs_of_an_earlier_commit(tree, capsys):
    """--moved: a line that stands once, or as often as the logs name it, is found by its text; another is refused."""
    old = "def f():\n    p[0] = 1\n    p[1] = 2\n\n\ndef g():\n    p[1] = 2\n    q[3] = 4\n    r[5] = 6\n"
    log = "".join(site("./fam/a.mojo", old, n, "[") for n in (2, 3, 7, 8, 9))
    now = "# one more line\n" + old.replace("r[5]", "r[6]") + "\n\ndef h(q: List[Int]):\n    q[3] = 4\n"
    root = tree({"src/fam/a.mojo": now}, log)
    assert run(root, "--write") == 1
    assert (root / "src/fam/a.mojo").read_text() == now
    capsys.readouterr()
    assert run(root, "--moved", "--write") == 1
    said = capsys.readouterr().out
    assert (root / "src/fam/a.mojo").read_text() == now.replace("p[", "p[unsafe_offset=")
    assert "the line stands 2 times and the logs name 1 | q[3] = 4" in said
    assert "the line is gone | r[5] = 6" in said
    assert "places=3 already=0 refused=2" in said
    assert run(root, "--moved", "--write") == 1  # again: nothing more changes
    assert "places=0 already=3 refused=2" in capsys.readouterr().out


def test_generated_absent_and_limited_files(tree, capsys):
    text = "# GENERATED by tools/ops/gen_x.py from y; do not edit\ndef f():\n    p[0] = 1\n"
    plain = "\ndef f():\n    p[0] = 1\n"
    log = (site("./core/rows.mojo", text, 3, "p[") + site("./core/written_by_the_build.mojo", text, 3, "p[")
           + site("/private/var/stage/host_identical/capi/front.mojo", plain, 3, "p[") + site("./fam/a.mojo", plain, 3, "p["))
    root = tree({"src/core/rows.mojo": text, "src/capi/front.mojo": plain, "src/fam/a.mojo": plain}, log)
    assert run(root, "--write", "--report", str(root / "report.txt"), "capi", "src/core") == 1
    said = capsys.readouterr().out
    assert "written by tools/ops/gen_x.py: change the generator" in said
    assert "GETITEM ABSENT written_by_the_build.mojo 1 places" in said
    assert (root / "report.txt").read_text() == said
    assert (root / "src/core/rows.mojo").read_text() == text
    assert "p[unsafe_offset=0]" in (root / "src/capi/front.mojo").read_text()
    assert (root / "src/fam/a.mojo").read_text() == plain  # outside the paths asked for
    with pytest.raises(SystemExit):
        run(root, "no/such/place")


def test_the_form_a_split_build_stages(tree):
    """Two files stand for one staged path: the line the log shows says which."""
    one, two = "def f():\n    p[0] = 1\n", "def f():\n    q[7] = 1\n"
    root = tree({"src/core/seam.mojo": one, "src/capi/split/front/core/seam.mojo": two},
                site("./core/seam.mojo", one, 2, "p[") + site("./core/seam.mojo", two, 2, "q["))
    assert run(root, "--write") == 0
    assert "p[unsafe_offset=0]" in (root / "src/core/seam.mojo").read_text()
    assert "q[unsafe_offset=7]" in (root / "src/capi/split/front/core/seam.mojo").read_text()


PATCH = '''An arm.
diff --git a/fam/a.mojo b/fam/a.mojo
--- a/fam/a.mojo
+++ b/fam/a.mojo
@@ -2,6 +2,6 @@

 def fill(p: MutPointer[Int32, MutAnyOrigin], n: List[Int]):
     var q = p
-    p[0] = Int32(n[0])  # p[0] of a comment stays
+    p[1] = Int32(n[0]) + r[0]
     p[n[1]] = q[p[2]]
     q[
'''


def test_a_patch_follows_its_file(tree, capsys):
    """The rewritten patch applies to the rewritten file and faults what it faulted. Its hunk is one line off, as an older
    patch's is."""
    root = tree({"src/fam/a.mojo": BODY, "src/fam/sabotage/arm.patch": PATCH,
                 "experiments/removed/old.patch": PATCH}, warnings_of(BODY))
    before = applied(root)
    assert run(root, "--write") == 0
    said = capsys.readouterr().out
    assert "GETITEM LEFT src/fam/sabotage/arm.patch (src/fam/a.mojo) added line: r[...] not indexed elsewhere" in said
    assert "patches=1 patch_hunks_refused=0 added_left=1" in said
    patch = (root / "src/fam/sabotage/arm.patch").read_text()
    assert "-    p[unsafe_offset=0] = Int32(n[0])" in patch
    assert "+    p[unsafe_offset=1] = Int32(n[0]) + r[0]\n" in patch
    assert (root / "experiments/removed/old.patch").read_text() == PATCH
    assert applied(root).replace("unsafe_offset=", "") == before


def applied(root):
    """The file with the patch applied, as the fault runner applies it (from src/)."""
    whole = (root / "src/fam/a.mojo").read_text()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "apply", "--directory=src", "src/fam/sabotage/arm.patch"], cwd=root, check=True)
    out = (root / "src/fam/a.mojo").read_text()
    assert out != whole
    (root / "src/fam/a.mojo").write_text(whole)
    return out


def test_a_patch_that_no_longer_quotes_its_file(tree, capsys):
    stale = PATCH.replace("var q = p", "var q = n")
    root = tree({"src/fam/a.mojo": BODY, "src/fam/sabotage/arm.patch": stale}, warnings_of(BODY))
    assert run(root, "--write") == 1
    assert (root / "src/fam/sabotage/arm.patch").read_text() == stale
    assert "quotes lines the file does not hold" in capsys.readouterr().out


def test_an_added_subscript_the_function_does_not_decide():
    text = b"    a[1] = b[2] + c[3] + List[Int](d[0])\n    d[4] = x[]"
    new, left = GR.added_lines(text, {b"a": {True}, b"b": {False}, b"c": {True, False}, b"d": {True}})
    assert new == (b"    a[unsafe_offset=1] = b[2] + c[3] + List[Int](d[unsafe_offset=0])\n"
                   b"    d[unsafe_offset=4] = x[]")
    assert left == [(b"c", "written both ways in the function")]


def test_the_function_around_a_hunk():
    lines = (b"import a\n\n\ndef one():\n    pass\n\n\nstruct S:\n    var x: Int\n\n    def two(self):\n        pass\n\n"
             b"    def three(self):\n        pass\n\n\ndef four():\n    pass").split(b"\n")
    assert GR.function_span(lines, 4, 5) == (3, 7)
    assert GR.function_span(lines, 11, 12) == (10, 13)
    assert GR.function_span(lines, 14, 15) == (13, 17)
    assert GR.function_span(lines, 18, 19) == (17, 19)


def test_the_expression_before_a_bracket():
    text = b"return _IntPtr(unsafe_from_address=f(a[0]))[at] + s.x[i][j]"
    mask = GR.code_mask(text)
    assert GR.base_text(text, mask, text.index(b"[at]")) == b"_IntPtr(unsafe_from_address=f(a[0]))"
    assert GR.base_text(text, mask, text.index(b"[j]")) == b"s.x[i]"


def test_the_insertion_refuses_to_change_anything_else():
    assert GR.insert(b"p[0]", [2]) == b"p[unsafe_offset=0]"
    assert GR.insert(b"p[0]", []) == b"p[0]"
