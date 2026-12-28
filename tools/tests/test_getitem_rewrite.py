# SPDX-License-Identifier: Apache-2.0
"""tools/ops/getitem_rewrite.py: the deprecated pointer forms (`p[i]`, `p + i`, `UnsafePointer`, ..) become the new ones where
a build log says so. Every test writes a small tree and the log a compiler would print for it; nothing of the repository is
read or compiled."""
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
    text = "# GENERATED by tools/ops/gen_function_schema.py from y; do not edit\ndef f():\n    p[0] = 1\n"
    plain = "\ndef f():\n    p[0] = 1\n"
    log = (site("./core/rows.mojo", text, 3, "p[") + site("./core/written_by_the_build.mojo", text, 3, "p[")
           + site("/private/var/stage/host_identical/capi/front.mojo", plain, 3, "p[") + site("./fam/a.mojo", plain, 3, "p["))
    root = tree({"src/core/rows.mojo": text, "src/capi/front.mojo": plain, "src/fam/a.mojo": plain}, log)
    assert run(root, "--write", "--report", str(root / "report.txt"), "capi", "src/core") == 1
    said = capsys.readouterr().out
    assert "written by tools/ops/gen_function_schema.py: change the generator" in said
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


def test_a_line_that_both_staged_forms_hold(tree, capsys):
    """The same line at the same number of both: the log cannot say which was staged, and both are converted, once. At two
    numbers (--moved) the one that stands at the logged number is."""
    both = "def f():\n    p[0] = 1\n"
    plain, split = both + "    r[1] = 2\n", both + "    pass\n    r[1] = 2\n"
    root = tree({"src/core/seam.mojo": plain, "src/capi/split/front/core/seam.mojo": split},
                site("./core/seam.mojo", plain, 2, "p[") + site("./core/seam.mojo", split, 4, "r["))
    assert run(root, "--write", "--moved") == 0
    now = [(root / p).read_text() for p in ("src/core/seam.mojo", "src/capi/split/front/core/seam.mojo")]
    assert now == [plain.replace("p[", "p[unsafe_offset="), split.replace("[", "[unsafe_offset=")]
    capsys.readouterr()
    assert run(root, "--write", "--moved") == 0  # again: neither changes
    assert "files=0 places=0 already=3 refused=0" in capsys.readouterr().out
    assert now == [(root / p).read_text() for p in ("src/core/seam.mojo", "src/capi/split/front/core/seam.mojo")]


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
    new, left = GR.added_lines(text, {(b"[", b"a"): {True}, (b"[", b"b"): {False}, (b"[", b"c"): {True, False},
                                      (b"[", b"d"): {True}})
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
    with pytest.raises(AssertionError):
        GR.rewritten(b"p[0]", [(2, 3, b"1")])
    with pytest.raises(AssertionError):
        GR.rewritten(b"p + n", [(1, 4, b".unsafe_offset("), (2, 3, b"")])


# ------------------------------------------------------------------------------------------------- the other forms

MESSAGE = {form.decode(): text.decode() for text, form in GR._MESSAGES.items()}


def told(form, text, line, expr, caret, nth=0, rel="./fam/a.mojo"):
    """The warning about `form` on the nth `expr` of `line` (from one): the marks cover it, the caret is `caret` bytes in."""
    row, low = text.split("\n")[line - 1], -1
    for _ in range(nth + 1):
        low = row.index(expr, low + 1)
    marks = " " * low + "~" * caret + "^" + "~" * (len(expr) - caret - 1)
    return "%s:%d:%d: warning: %s\n%s\n%s\n<unknown>:0: note: declared here\n" % (
        rel, line, low + caret + 1, MESSAGE.get(form, form), row, marks)


FORMS = '''"""A module."""
from std.memory import alloc, UnsafePointer, bitcast


def f(var p: P, q: Q, n: Int, u: UInt32) -> Int:
    g(p + n * 2, p + (n + 1), p + n + 1)  # p + n stays
    var a = p - u
    p += n * 2  # on
    var b = (
        q.at(0)
        + n
        * 2
    )
    var c = alloc[Int](n)
    c.free()
    return Int(UnsafePointer(to=n).bitcast[Int]()[])


struct S:
    def __del__(deinit self):
        self.p[self.n + 1] = (self.p + self.n).load[width=2]()
'''

NEW_FORMS = '''"""A module."""
from std.memory.alloc import unsafe_alloc
from std.memory import bitcast


def f(var p: P, q: Q, n: Int, u: UInt32) -> Int:
    g(p.unsafe_offset(n * 2), p.unsafe_offset(n + 1), p.unsafe_offset(n).unsafe_offset(1))  # p + n stays
    var a = p.unsafe_offset(-Int(u))
    p = p.unsafe_offset(n * 2)  # on
    var b = (
        q.at(0)
        .unsafe_offset(n
        * 2)
    )
    var c = unsafe_alloc[Int](n)
    c.unsafe_free()
    return Int(Pointer(to=n).unsafe_bitcast[Int]()[])


struct S:
    def __deinit__(deinit self):
        self.p[unsafe_offset=self.n + 1] = (self.p.unsafe_offset(self.n)).unsafe_load[width=2]()
'''


def forms_log(text=FORMS):
    return "".join((
        told("__add__", text, 6, "p + n * 2", 2), told("__add__", text, 6, "p + (n + 1)", 2),
        told("__add__", text, 6, "p + n", 2, 1), told("__add__", text, 6, "p + n + 1", 6),
        told("__sub__", text, 7, "p - u", 2), told("__iadd__", text, 8, "p += n * 2", 2),
        told("__add__", text, 11, "        + n", 8), told("alloc", text, 14, "alloc", 0), told("free", text, 15, ".free", 0),
        told("UnsafePointer", text, 16, "UnsafePointer", 0), told("bitcast", text, 16, ".bitcast", 0),
        told("__del__", text, 20, "__del__", 0), told("__getitem__", text, 21, "self.p[self.n + 1]", 6),
        told("__add__", text, 21, "self.p + self.n", 7), told("load", text, 21, ".load", 0)))


def test_every_form_and_a_second_pass(tree, capsys):
    root = tree({"src/fam/a.mojo": FORMS}, forms_log())
    assert run(root, "--write") == 0
    assert (root / "src/fam/a.mojo").read_text() == NEW_FORMS
    said = capsys.readouterr().out
    assert "GETITEM DIR src/fam 15" in said and "GETITEM FORM __add__ 6" in said and "GETITEM FORM __del__ 1" in said
    for more in ((), ("--moved",)):  # the same logs again: the line the pass added does not lose the places under it
        assert run(root, "--write", *more) == 0
        assert (root / "src/fam/a.mojo").read_text() == NEW_FORMS
        assert "files=0 places=0 already=15 refused=0" in capsys.readouterr().out


@pytest.mark.parametrize("old, new", [
    ("p + -1", "p.unsafe_offset(-1)"),
    ("p + n if c else q", "p.unsafe_offset(n) if c else q"),
    ("p + n, m", "p.unsafe_offset(n), m"),
    ("p + f(a, b) * 2", "p.unsafe_offset(f(a, b) * 2)"),
    ("p + x.y[k] // 2", "p.unsafe_offset(x.y[k] // 2)"),
    ("p + (a + b) * 2", "p.unsafe_offset((a + b) * 2)"),
    ("p + n < q", "p.unsafe_offset(n) < q"),
    ("p+n", "p.unsafe_offset(n)"),
    ("p + n  # why", "p.unsafe_offset(n)  # why"),
    ("t(to=x) + n", "t(to=x).unsafe_offset(n)"),
    ("p + -Int(n)", "p.unsafe_offset(-Int(n))"),
    ("p + Int(n)", "p.unsafe_offset(Int(n))"),
])
def test_where_a_sum_ends(old, new):
    text = b"g(" + old.encode() + b"\n)"
    mask = GR.code_mask(text)
    one = GR.pointer_sum(text, mask, GR.line_depths(text, mask), text.index(b"+"), b"__add__", {})
    assert GR.rewritten(text, one.edits) == b"g(" + new.encode() + b"\n)"


#: A sum whose left side ends in a number: the sums before it on the line decide where it begins. Each is a line of src/.
@pytest.mark.parametrize("line, sums, now", [
    ("    var item = words + 1 + 4 * k", ("words + 1", "words + 1 + 4 * k"),
     "    var item = words.unsafe_offset(1).unsafe_offset(4 * k)"),
    ("    var den = lp + task * E * 3 + E", ("lp + task * E * 3", "lp + task * E * 3 + E"),
     "    var den = lp.unsafe_offset(task * E * 3).unsafe_offset(E)"),
    ("    row(s(\"std + 2\"), w + 2 + points + folds * points + points, points)",
     ("w + 2", "w + 2 + points", "w + 2 + points + folds * points", "w + 2 + points + folds * points + points"),
     "    row(s(\"std + 2\"), w.unsafe_offset(2).unsafe_offset(points).unsafe_offset(folds * points).unsafe_offset(points), points)"),
    ("    poly(p, dst + 3 + nz + 1, ONE)", ("dst + 3", "dst + 3 + nz", "dst + 3 + nz + 1"),
     "    poly(p, dst.unsafe_offset(3).unsafe_offset(nz).unsafe_offset(1), ONE)"),
    ("    var B = a + 1 + n * n + Int(s[LEN + t]) * n", ("a + 1", "a + 1 + n * n", "a + 1 + n * n + Int(s[LEN + t]) * n"),
     "    var B = a.unsafe_offset(1).unsafe_offset(n * n).unsafe_offset(Int(s[LEN + t]) * n)"),
    ("    return at(a[X]) + 1 + words * i", ("at(a[X]) + 1", "at(a[X]) + 1 + words * i"),
     "    return at(a[X]).unsafe_offset(1).unsafe_offset(words * i)"),
    ("    var c = oi + 2 + (nb + 1)", ("oi + 2", "oi + 2 + (nb + 1)"), "    var c = oi.unsafe_offset(2).unsafe_offset(nb + 1)"),
    ("    copy(aid + 2 + (g.m + at) * n, u)", ("aid + 2", "aid + 2 + (g.m + at) * n"),
     "    copy(aid.unsafe_offset(2).unsafe_offset((g.m + at) * n), u)"),
    ("    return x + self.k() + 1 + Int(self.t)", ("x + self.k()", "x + self.k() + 1", "x + self.k() + 1 + Int(self.t)"),
     "    return x.unsafe_offset(self.k()).unsafe_offset(1).unsafe_offset(Int(self.t))"),
])
def test_a_sum_after_a_number(tree, capsys, line, sums, now):
    text = "def f():\n%s\n" % line
    log = "".join(told("__add__", text, 2, one, len(before) + 1)
                  for before, one in zip((sums[0].split(" + ")[0],) + sums, sums))
    root = tree({"src/fam/a.mojo": text}, log)
    assert run(root, "--write") == 0
    assert (root / "src/fam/a.mojo").read_text() == "def f():\n%s\n" % now
    capsys.readouterr()
    assert run(root, "--write", "--moved") == 0  # again: nothing changes
    assert "files=0 places=0 already=%d refused=0" % len(sums) in capsys.readouterr().out


@pytest.mark.parametrize("line, sums", [
    ("    var a = 1 + p", ("1 + p",)),  # the pointer on the right: no rule
    ("    var a = p + 1 + n", ("p + 1 + n",)),  # the log names the second sum alone
    ("    var a = x * p + 1 + n", ("p + 1", "p + 1 + n")),
])
def test_a_number_that_ends_no_known_sum_is_refused(tree, capsys, line, sums):
    text = "def f():\n%s\n" % line
    log = "".join(told("__add__", text, 2, one, one.rindex("+")) for one in sums)
    root = tree({"src/fam/a.mojo": text}, log)
    assert run(root, "--write") == 1
    assert (root / "src/fam/a.mojo").read_text() == text
    assert "refused=%d" % len(sums) in capsys.readouterr().out


@pytest.mark.parametrize("line, form, expr, caret, why", [
    ("    var a = x * p + n", "__add__", "p + n", 2, "the left side is part of a larger expression"),
    ("    var a = p + n * 2", "__add__", "p + n", 2, "the compiler's marks delimit another expression"),
    ("    var a = p + n ^ m", "__add__", "p + n", 2, "a `^` on the right side"),
    ("    var a = p + \"n\"", "__add__", "p + \"n\"", 2, "text on the right side"),
    ("    var a = p - n", "__add__", "p - n", 2, "no such operator there"),
    ("    s.q[0] += n", "__iadd__", "s.q[0] += n", 7, "the left side of the assignment is not a plain name"),
    ("    var a = p.load", "load", ".load", 0, "the name is not called"),
    ("    var a = p.loads(0)", "load", ".load", 0, "no such name there"),
    ("    var a = \"alloc[Int](1)\"", "alloc", "alloc", 0, "no such name there"),
    ("    var a = p.gone()", "'gone' is deprecated, use 'here' instead", ".gone", 0,
     "no rule for: 'gone' is deprecated, use 'here' instead"),
])
def test_what_is_refused_of_the_other_forms(tree, capsys, line, form, expr, caret, why):
    text = "import x\n\n\ndef f():\n%s\n" % line
    root = tree({"src/fam/a.mojo": text}, told(form, text, 5, expr, caret))
    assert run(root, "--write") == 1
    assert (root / "src/fam/a.mojo").read_text() == text
    assert "GETITEM REFUSED src/fam/a.mojo:5:%d %s |" % (line.index(expr) + caret + 1, why) in capsys.readouterr().out


@pytest.mark.parametrize("imports, more, now", [
    ("from std.memory import alloc  # why\n", "", "from std.memory.alloc import unsafe_alloc  # why\n"),
    ("from core.x import y\n", "", "from std.memory.alloc import unsafe_alloc\nfrom core.x import y\n"),
    # another use of the name, which no log named: the name stays imported
    ("from std.memory import alloc\n", "    return alloc(Layout[Int](length=1))\n",
     "from std.memory.alloc import unsafe_alloc\nfrom std.memory import alloc\n"),
    ("from std.memory.alloc import unsafe_alloc\n", "", "from std.memory.alloc import unsafe_alloc\n"),
])
def test_the_import_of_unsafe_alloc(tree, imports, more, now):
    body = "\n\ndef f():\n    var c = alloc[Int](1)\n" + more
    text = imports + body
    root = tree({"src/fam/a.mojo": text}, told("alloc", text, 5, "alloc", 0))
    assert run(root, "--write") == 0
    assert (root / "src/fam/a.mojo").read_text() == now + body.replace("alloc[", "unsafe_alloc[")


def test_a_file_without_an_import_keeps_alloc(tree, capsys):
    text = "def f():\n    var c = alloc[Int](1)\n    c.free()\n"
    root = tree({"src/fam/a.mojo": text}, told("alloc", text, 2, "alloc", 0) + told("free", text, 3, ".free", 0))
    assert run(root, "--write") == 1
    assert (root / "src/fam/a.mojo").read_text() == text.replace("free", "unsafe_free")
    assert "the file has no import to put unsafe_alloc's before" in capsys.readouterr().out


def test_the_last_use_of_unsafe_pointer_takes_its_import_with_it(tree):
    text = "from std.memory import UnsafePointer\n\n\ndef f(n: Int):\n    g(UnsafePointer(to=n))\n"
    root = tree({"src/fam/a.mojo": text}, told("UnsafePointer", text, 5, "UnsafePointer", 0))
    assert run(root, "--write") == 0
    assert (root / "src/fam/a.mojo").read_text() == text.replace("UnsafePointer", "Pointer")


def test_a_patch_over_the_line_the_pass_adds(tree):
    text = '"""A module."""\nfrom core.x import y\n\n\ndef f(p: P):\n    var c = alloc[Int](1)\n    c.free()\n'
    patch = ('--- a/fam/a.mojo\n+++ b/fam/a.mojo\n@@ -1,7 +1,8 @@\n """A module."""\n from core.x import y\n \n \n def f(p: P):\n'
             '     var c = alloc[Int](1)\n-    c.free()\n+    _ = c.free()\n+    g(UnsafePointer(to=c), z.unsafe_ptr())\n')
    root = tree({"src/fam/a.mojo": text, "src/fam/sabotage/arm.patch": patch},
                told("alloc", text, 6, "alloc", 0) + told("free", text, 7, ".free", 0))
    assert run(root, "--write") == 0
    assert applied(root) == ('"""A module."""\nfrom std.memory.alloc import unsafe_alloc\nfrom core.x import y\n\n\ndef f(p: P):\n'
                             '    var c = unsafe_alloc[Int](1)\n    _ = c.unsafe_free()\n'
                             '    g(Pointer(to=c), z.unsafe_ptr())\n')


def test_the_sums_of_an_added_line():
    text = b"    g(p + n, r + n, p - n, s + a + b, p + 1 + n, 1 + n, 2 - n)"
    new, left = GR.added_lines(text, {(b"+", b"p"): {True}, (b"[", b"s"): {True}, (b"[", b"p"): {True}})
    assert new == (b"    g(p.unsafe_offset(n), r + n, p - n, s.unsafe_offset(a).unsafe_offset(b), "
                   b"p.unsafe_offset(1).unsafe_offset(n), 1 + n, 2 - n)")
    assert left == [(b"p", "a step back or the distance of two pointers")]


@pytest.mark.parametrize("shown, now", [
    ("p + n", "p - n"), ("p += n", "p = q.unsafe_offset(n)"), ("a[i]", "a[j]"), ("x.load(0)", "x.store(0)"),
    ("p + n * 2", "(p + n) * 2"),
])
def test_two_lines_that_are_not_one(shown, now):
    assert GR.align(shown.encode(), now.encode()) is None
