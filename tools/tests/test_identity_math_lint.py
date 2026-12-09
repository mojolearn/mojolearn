# SPDX-License-Identifier: Apache-2.0
"""tools/identity_math_lint.py: a raw std.math call is a site, a comment or docstring is not; the allow list matches by
(file, function, op), reports stale and malformed lines; the power operator is flagged unless its exponent is proved
integer (an int literal, or int literals and names declared Int in the site's top-level block or at the file's top
level); sources under src/ are named import-root-relative, and the seam library is out of scope (lane mathlint,
2026-12-09). Pure functions over small texts: nothing to split."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import identity_math_lint as lint  # noqa: E402


def ops(text, path="fam/x.mojo"):
    return [(fn, op) for _p, _ln, fn, op in lint.sites(path, text) + lint.pow_sites(path, text)]


def test_raw_call_is_a_site_and_comments_are_not():
    text = ('from std.math import sqrt, exp\n'
            '"""sqrt(x) in a docstring"""\n'
            'def f(x: Float64) -> Float64:\n'
            '    # sqrt(x) in a comment\n'
            '    var s = "exp(1)"\n'
            '    return sqrt(x) + exp(x)\n')
    assert ops(text) == [("f", "exp"), ("f", "sqrt")]  # one line: sorted by op


def test_qualified_call_and_no_import():
    assert ops("import math\ndef g(x: Float32) -> Float32:\n    return math.tanh(x)\n") == [("g", "tanh")]
    assert ops("def h(x: Float32) -> Float32:\n    return sqrt(x)\n") == []  # no std.math import: a local sqrt


def test_aliased_import_is_resolved_in_the_file():
    text = ("from std.math import sqrt as s, exp as e64, fma as f\n"
            "from std.math import (\n"
            "    log as ln,  # a comment\n"
            "    tanh,\n"
            ")\n"
            "def f1(x: Float64) -> Float64:\n"
            "    return s(x) + e64(x) + ln(x) + tanh(x) + f(x, x, x)\n"
            "def f2(x: Float64) -> Float64:\n"
            "    return sqrt(x) + exp(x)\n")  # the original names are not imported here: local functions
    assert ops(text) == [("f1", "exp"), ("f1", "log"), ("f1", "sqrt"), ("f1", "tanh")]
    assert ops("import std.math as m\ndef g(x: Float32) -> Float32:\n    return m.exp(x) + mm.exp(x)\n") == [
        ("g", "exp")]
    assert ops("from std.math import sqrt as host_sqrt\ndef h(x: Float64) -> Float64:\n"
               "    return my_host_sqrt(x) + obj.host_sqrt(x)\n") == []  # another name, an attribute


def test_seam_library_and_checks_are_out_of_scope_and_src_is_import_root():
    assert lint.import_rel("src/core/x.mojo") == "core/x.mojo"
    assert lint.import_rel("packaging/a.mojo") == "packaging/a.mojo"
    assert not lint.in_scope(lint.import_rel("src/checks/numerics.mojo"))
    assert not lint.in_scope(lint.import_rel("src/fam/checks/t.mojo"))
    assert not lint.in_scope(lint.import_rel("src/fam/host/fam_oracle.mojo"))
    assert not lint.in_scope("bench/a.mojo")
    assert lint.in_scope(lint.import_rel("src/core/d64_words.mojo"))


def test_allow_list_matches_reports_stale_and_malformed():
    allow, bad = lint.read_allow(
        "# comment\n"
        "fam/x.mojo:f:sqrt  # SAFE-EXACT: host binary64\n"
        "fam/x.mojo:gone:exp  # SAFE-FAST: else arm\n"
        "fam/x.mojo:f:exp  # SAFE-ROW: vendor_math: the relaxed row\n"
        "fam/x.mojo:f:log  # SAFE-ROW: nonsense_row: an unknown row\n"
        "fam/x.mojo:f:log2\n")
    assert len(bad) == 2
    found = [("fam/x.mojo", 6, "f", "sqrt"), ("fam/x.mojo", 6, "f", "exp"), ("fam/x.mojo", 7, "f", "log1p")]
    unlisted, stale = lint.judge(found, allow)
    assert unlisted == [("fam/x.mojo", 7, "f", "log1p")]
    assert stale == [("fam/x.mojo", "gone", "exp")]


def test_pow_int_literal_and_int_names_pass():
    text = ("comptime K = 3\n"
            "def f(x: Float64, n: Int) -> Float64:\n"
            "    var m = 4\n"
            "    var a = x ** 2 + x ** (3) + x ** 0x2 + x ** n + x ** (n - 1) + x ** (m * 2) + x ** (n // 2) + x ** K\n"
            "    for i in range(n):\n"
            "        a += x ** i\n"
            "    return a\n")
    assert ops(text) == []


def test_pow_float_and_unproved_exponents_are_flagged():
    cases = ("x ** 0.5", "x ** p", "x ** Float64(t)", "x ** (1.0 / p)", "x ** (n / 2)", "x ** self.b",
             "x ** f(n)", "x ** (a + b)", "x ** e", "x ** -q")
    for expr in cases:
        text = ("def g[D: DType](x: Scalar[D], e: Scalar[D], p: Float64, n: Int, a: Float32, b: Float32,"
                " q: Scalar[D]) -> Float64:\n"
                f"    return {expr}\n")
        assert ops(text) == [("g", lint.POW_OP)], expr


def test_pow_int_name_from_another_block_is_not_seen():
    text = ("def a(n: Int) -> Int:\n"
            "    return n\n"
            "def b(x: Float64) -> Float64:\n"
            "    return x ** n\n")
    assert ops(text) == [("b", lint.POW_OP)]


def test_pow_closure_sees_the_enclosing_function_ints():
    text = ("def outer(x: Float64, n: Int) -> Float64:\n"
            "    def inner(y: Float64) -> Float64:\n"
            "        return y ** n\n"
            "    return inner(x)\n")
    assert ops(text) == []


def test_variadic_keywords_are_not_the_operator():
    assert ops("def f(*args, **kwargs):\n    pass\n") == []
    assert ops("def f(a: Int, **kwargs):\n    pass\n") == []


def test_repository_allow_list_is_well_formed():
    _allow, bad = lint.read_allow((ROOT / lint.ALLOW).read_text())
    assert bad == []
