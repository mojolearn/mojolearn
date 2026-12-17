# SPDX-License-Identifier: Apache-2.0
"""tools/mojo_name_lint.py over small fixture trees of .mojo files written to a temporary directory (lane w45-name-lint,
2026-12-13): one test per rule, each with the real case that cost a box round, and the forms that must stay silent.
Each fixture tree is a handful of short files parsed in this process (a pool would cost more than the parse); the
pool path itself is exercised once (test_parse_all_uses_the_pool_and_walks_a_fixture_tree)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import mojo_name_lint as lint  # noqa: E402


def run(tmp_path, files, overlay=None, rules=None):
    """The findings over `files` ({repository path: text}) as (report path, line, rule, name)."""
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    infos = [lint.parse(rel, (tmp_path / rel).read_text()) for rel in sorted(files)]
    out = [(lint.import_rel(f[0]), f[1], f[2], f[3]) for f in lint.check(infos, overlay)]
    return [f for f in out if rules is None or f[2] in rules]


ABI = ("comptime MEMBER_GIL_FREE = 1\n"
       "comptime MEMBER_DEVICE_X_FIT = 2\n"
       "comptime MEMBER_DEVICE_X_PREDICT = 4\n")
DEVICE_IO = ("def member_is_handoff(flags: Int) -> Bool:\n"
             "    return flags != 0\n"
             "\n"
             "def member_handoff_enter(flags: Int) raises:\n"
             "    pass\n")
SVM_BODY = ("\n"
            "def fit(flags: Int) raises -> Int:\n"
            "    var on_device = flags & MEMBER_DEVICE_X_FIT\n"
            "    if member_is_handoff(flags):\n"
            "        member_handoff_enter(flags)\n"
            "    var s = \"MEMBER_DEVICE_X_PREDICT\"\n"
            "    return on_device | MEMBER_DEVICE_X_PREDICT | MEMBER_GIL_FREE\n")


def test_unknown_name_the_kernel_svm_member_case(tmp_path):
    # 2026-12-12: svm/kernel_svm_member.mojo used four names it never imported (two box rounds)
    svm = ('"""SVC as a member: MEMBER_DEVICE_X_FIT in a docstring is no use."""\n'
           "from core.member_abi import (\n"
           "    MEMBER_GIL_FREE,  # a comment naming member_is_handoff is no use\n"
           ")\n" + SVM_BODY)
    files = {"src/core/member_abi.mojo": ABI, "src/core/member_device_io.mojo": DEVICE_IO,
             "src/svm/kernel_svm_member.mojo": svm}
    assert run(tmp_path, files) == [
        ("svm/kernel_svm_member.mojo", 7, "unknown-name", "MEMBER_DEVICE_X_FIT"),
        ("svm/kernel_svm_member.mojo", 8, "unknown-name", "member_is_handoff"),
        ("svm/kernel_svm_member.mojo", 9, "unknown-name", "member_handoff_enter"),
        ("svm/kernel_svm_member.mojo", 11, "unknown-name", "MEMBER_DEVICE_X_PREDICT"),
    ]


def test_unknown_name_silent_once_imported(tmp_path):
    svm = ("from core.member_abi import (\n"
           "    MEMBER_GIL_FREE,\n"
           "    MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT,\n"
           ")\n"
           "from core.member_device_io import member_is_handoff, member_handoff_enter as member_handoff_enter\n"
           + SVM_BODY)
    files = {"src/core/member_abi.mojo": ABI, "src/core/member_device_io.mojo": DEVICE_IO,
             "src/svm/kernel_svm_member.mojo": svm}
    assert run(tmp_path, files) == []


def test_bindings_attributes_and_keywords_are_not_unknown(tmp_path):
    names = ("comptime count = 1\ncomptime width = 2\ncomptime entry = 3\ncomptime total = 4\ncomptime other = 5\n"
             "comptime field_a = 6\ncomptime dtype_x = 7\ncomptime arg_k = 8\ncomptime nested = 9\n"
             "struct MemberStore:\n    var n: Int\n"
             "def helper() -> Int:\n    return 1\n")
    user = ("def f[width: Int](count: Int, ref [_] other: Int) raises -> Int:\n"   # 1
            "    var total = count + width + other\n"                               # 2
            "    for entry in range(3):\n"                                          # 3
            "        total += entry\n"                                              # 4
            "    def task(u: Int) {imm total}:\n"                                   # 5
            "        pass\n"                                                        # 6
            "    var y = g(total=1).field_a\n"                                      # 7
            "    with open(\"p\") as fh:\n"                                         # 8
            "        pass\n"                                                        # 9
            "    var s: MemberStore = make()\n"                                     # 10
            "    comptime P[dtype_x: DType] = Scalar[dtype_x]\n"                    # 11
            "    var cb: def(arg_k: Int) -> None\n"                                 # 12
            "    nested = 2\n"                                                      # 13
            "    return total\n")                                                   # 14
    files = {"src/core/names.mojo": names, "src/fam/user.mojo": user}
    # the type of a typed local is a read: MemberStore is defined in core/names.mojo and not imported here
    assert run(tmp_path, files) == [("fam/user.mojo", 10, "unknown-name", "MemberStore")]


def test_unknown_name_conservative_cases(tmp_path):
    defs = "comptime N = 3\ndef min(a: Int, b: Int) -> Int:\n    return a\ncomptime ab = 1\n"
    user = ("def f() -> Int:\n"
            "    return min(N, ab) + not_defined_anywhere(1)\n")
    # one- and two-character names, prelude names and names no repository module defines are never reported
    assert run(tmp_path, {"src/core/d.mojo": defs, "src/fam/u.mojo": user}) == []


def test_strip_keeps_lines_and_reads_comments_and_strings_in_order():
    text = ('var a = "x # not a comment"  # MEMBER_X """ not a docstring\n'
            "var b = MEMBER_Y\n"
            "s = '''multi\nline MEMBER_Z'''\n"
            "var c = `pop.add` + 1\n")
    code = lint.strip(text)
    assert code.count("\n") == text.count("\n")
    assert "MEMBER_Y" in code and "MEMBER_X" not in code and "MEMBER_Z" not in code and "pop" not in code


def test_import_missing(tmp_path):
    files = {
        "src/core/a.mojo": "from core.b import B_NAME\ncomptime A_NAME = 1\ndef a_fn():\n    pass\n",
        "src/core/b.mojo": "comptime B_NAME = 2\n",
        "src/fam/sibling.mojo": "comptime S1 = 1\n",
        "src/core/member_route_resolve.mojo": "comptime BASE = 1\n",
        "src/capi/split/front/core/member_route_resolve.mojo": "comptime FRONT_ONLY = 1\n",
        "src/fam/c.mojo": ("from core.a import A_NAME, a_fn, B_NAME\n"          # 1: B_NAME re-exported by core.a
                           "from core.a import NOT_THERE\n"                     # 2
                           "from core import b\n"                               # 3: a submodule
                           "from core.gone import X\n"                          # 4
                           "from std.memory import anything_at_all\n"           # 5: std: any name
                           "from max.tensor import Whatever\n"                  # 6
                           "from gpu import thread_idx\n"                       # 7: no repository directory
                           "from core.split_unit_names import SPLIT_UNIT_META\n"  # 8: generated by the split build
                           "from core.member_route_resolve import FRONT_ONLY\n"  # 9: the overlay's source answers
                           "import core.missing_mod as mm\n"                    # 10
                           "from .sibling import S1\n"                          # 11: relative
                           "from .sibling import S2\n"),                        # 12
    }
    overlay = {"core/member_route_resolve.mojo": "capi/split/front/core/member_route_resolve.mojo"}
    assert run(tmp_path, files, overlay) == [
        ("fam/c.mojo", 2, "import-missing", "core.a.NOT_THERE"),
        ("fam/c.mojo", 4, "import-missing", "core.gone"),
        ("fam/c.mojo", 10, "import-missing", "core.missing_mod"),
        ("fam/c.mojo", 12, "import-missing", "fam.sibling.S2"),
    ]


def test_tests_native_imports_as_native(tmp_path):
    files = {"tests/native/kit.mojo": "def kit_case() raises:\n    pass\n",
             "tests/native/x_check.mojo": "from native.kit import kit_case, kit_gone\n"}
    assert run(tmp_path, files) == [("tests/native/x_check.mojo", 1, "import-missing", "native.kit.kit_gone")]


PART6 = [
    'comptime assert 1 == 1, "module scope"',                     # 1  module-assert
    "from std.builtin.sort import sort",                          # 2
    "from std.memory import unsafe_memcpy",                       # 3
    "",                                                           # 4
    "def bad_out(out: Int) -> Int:",                              # 5  out in the convention slot
    "    return 1",                                               # 6
    "def good_out(mut out: List[Int], out_n: Int):",              # 7  silent: `mut out` compiles
    "    pass",                                                   # 8
    "def init_like(out self_like: Int):",                         # 9  silent: the out convention
    "    pass",                                                   # 10
    "def bad_case(case: Int, read x: Int):",                      # 11 case; the removed read convention
    "    var match = 1",                                          # 12
    "    for fn in range(3):",                                    # 13
    "        pass",                                               # 14
    "    var read = 2",                                           # 15
    "def call_state(handle: Int, method: String) raises -> Int:",  # 16 the parity_c_common.mojo case
    "    if handle > 0:",                                         # 17
    "        var method = 3",                                     # 18 silent: a nested block
    "    var handle = handle + 1",                                # 19 var-redeclare
    "    def inner(x: Int) -> Int:",                              # 20
    "        var handle = x",                                     # 21 silent: inner's own local
    "        return handle",                                      # 22
    "    return handle",                                          # 23
    "def lists(n: Int) -> List[Int]:",                            # 24
    "    var a = List[Int](1, 2)",                                # 25
    "    var b = List[Int](3)",                                   # 26
    "    var c = List[Int](length=1, fill=n)",                    # 27 silent
    "    var d = List[Int]([1, 2])",                              # 28 silent: one list argument
    "    var e = List[Int](capacity=n)",                          # 29 silent
    "    var f = List[Int32](Int32(0), Int32(256), __list_literal__=None)",  # 30 chunked_lm_head_check.mojo:46
    "    return a^",                                              # 31
    "def copy(dst: UnsafePointer[Int], src: UnsafePointer[Int], n: Int):",  # 32
    "    unsafe_memcpy(dst, src, n)",                             # 33
    "    unsafe_memcpy(",                                         # 34 silent: keywords over lines
    "        dest=dst, src=src, count=n",                         # 35
    "    )",                                                      # 36
    "def sorter(mut s: List[Int]):",                              # 37
    "    sort[_less](s)",                                         # 38
    "    sort(s, _less)",                                         # 39 silent
    "def unrolled():",                                            # 40
    "    @parameter",                                             # 41
    "    comptime for i in range(2):",                            # 42
    "        pass",                                               # 43
    "def py_default(binding: PythonObject = PythonObject(None), k: Int = Int(0)):",  # 44
    "    pass",                                                   # 45
    "struct Holder[E: AnyType]:",                                 # 46
    "    var p: Pointer[Int, MutAnyOrigin]",                      # 47
    "    var e: List[E]",                                         # 48
    "    var q: List[Self.E]",                                    # 49 silent
    "    def method(self, e: E):",                                # 50
    "        var z: List[E] = []",                                # 51 silent: not a field
]


def test_agents_part6_rules(tmp_path):
    found = run(tmp_path, {"src/fam/rules.mojo": "\n".join(PART6) + "\n"})
    assert [(line, rule, name) for _p, line, rule, name in found] == [
        (1, "module-assert", "<module>"),
        (5, "reserved-name", "out"),
        (11, "reserved-name", "case"),
        (11, "reserved-name", "read"),
        (12, "reserved-name", "match"),
        (13, "reserved-name", "fn"),
        (15, "reserved-name", "read"),
        (19, "var-redeclare", "call_state/handle"),
        (25, "list-positional", "lists"),
        (26, "list-positional", "lists"),
        (30, "list-literal-keyword", "lists"),
        (30, "list-positional", "lists"),
        (33, "memcpy-keywords", "copy"),
        (38, "sort-parameter", "sorter"),
        (41, "parameter-decorator", "unrolled"),
        (44, "default-call", "py_default/binding"),
        (47, "field-anyorigin", "Holder.p"),
        (48, "struct-param-unqualified", "Holder.e"),
    ]


def test_discover_kernel(tmp_path):
    kernel = "from max.gpu import thread_idx\n\ndef _k(c: Int):\n    var i = Int(thread_idx.x)\n\n"
    files = {"tests/native/a_check.mojo": kernel + "def main() raises:\n"
                                          "    TestSuite.discover_tests[__functions_in_module()]().run()\n",
             "tests/native/b_check.mojo": kernel + "def main() raises:\n    var suite = TestSuite()\n",
             "tests/native/c_check.mojo": "def main() raises:\n"
                                          "    TestSuite.discover_tests[__functions_in_module()]().run()\n"}
    assert run(tmp_path, files) == [("tests/native/a_check.mojo", 7, "discover-kernel", "_k")]


def test_main_imported(tmp_path):
    files = {"tests/native/x_check.mojo": "def run_checks() raises:\n    pass\n\ndef main() raises:\n    run_checks()\n",
             "tests/native/x_suite.mojo": "def suite_checks() raises:\n    pass\n",
             "tests/native/all_checks.mojo": ("from native.x_check import run_checks\n"
                                              "from native.x_suite import suite_checks\n")}
    assert run(tmp_path, files) == [("tests/native/all_checks.mojo", 1, "main-imported", "native.x_check")]


WORDS = ("def word_raise(n: Int) raises -> Int:\n    return n\n"
         "def word_safe(n: Int) -> Int:\n    return n\n"
         "def word_mixed(n: Int) raises -> Int:\n    return n\n"
         "def word_mixed(n: Float64) -> Int:\n    return 0\n")
RAISES = [
    "from core.words import word_raise, word_safe, word_mixed",   # 1
    "from core.reexport import word_raise as wr",                 # 2
    "def _helper_raises(n: Int) raises -> Int:",                  # 3
    "    return n",                                               # 4
    "",                                                           # 5
    "def _label_set(mut dst: List[String], labels: Span[Byte], one_output: Bool):",  # 6 the meta_admit_search case
    "    var text = String(from_utf8=labels)",                    # 7
    "    dst.append(text)",                                       # 8
    "",                                                           # 9
    "def local_call(n: Int) -> Int:",                             # 10
    "    return _helper_raises(n)",                               # 11
    "",                                                           # 12
    "def imported_call(n: Int) -> Int:",                          # 13
    "    var a = word_safe(n)",                                   # 14 silent
    "    var b = word_mixed(n)",                                  # 15 silent: one overload does not raise
    "    return word_raise(n) + a + b",                           # 16
    "",                                                           # 17
    "def in_try(n: Int) -> Int:",                                 # 18
    "    try:",                                                   # 19
    "        return _helper_raises(n)",                           # 20 silent
    "    except e:",                                              # 21
    "        return word_raise(0)",                               # 22 the except suite is not protected
    "",                                                           # 23
    "def declared(n: Int) raises -> Int:",                        # 24
    "    return _helper_raises(n) + word_raise(n)",               # 25 silent
    "",                                                           # 26
    "def closure_inside(n: Int) raises:",                         # 27
    "    def task(i: Int):",                                      # 28
    "        _ = _helper_raises(i)",                              # 29 the closure does not raise
    "    try:",                                                   # 30
    "        def task2(i: Int):",                                 # 31
    "            _ = _helper_raises(i)",                          # 32 the outer try is not the closure's
    "        task2(1)",                                           # 33
    "    except:",                                                # 34
    "        pass",                                               # 35
    "",                                                           # 36
    "def shadow(word_raise: Int) -> Int:",                        # 37
    "    return word_raise(1)",                                   # 38 silent: a parameter
    "def raising_default(k: Int = _helper_raises(1)) raises:",    # 39 default-call
    "    pass",                                                   # 40
    "def via_reexport() -> Int:",                                 # 41
    "    return wr(1)",                                           # 42 re-exported one level
]


def test_raises(tmp_path):
    files = {"src/core/words.mojo": WORDS, "src/core/reexport.mojo": "from core.words import word_raise\n",
             "src/model_selection/meta_admit_search.mojo": "\n".join(RAISES) + "\n"}
    found = run(tmp_path, files)
    assert [(line, rule, name) for _p, line, rule, name in found] == [
        (7, "raises", "_label_set/String(from_utf8=)"),
        (11, "raises", "local_call/_helper_raises"),
        (16, "raises", "imported_call/word_raise"),
        (22, "raises", "in_try/word_raise"),
        (29, "raises", "task/_helper_raises"),
        (32, "raises", "task2/_helper_raises"),
        (39, "default-call", "raising_default/k"),
        (42, "raises", "via_reexport/wr"),
    ]


SEARCH = [
    "from core.native_descriptor_abi import NativeDescriptorCall",       # 1
    "from model_selection.meta_admit_select import meta_admit_select",   # 2
    "",                                                                  # 3
    "def meta_iterimp_renew_v1(code: Int) raises -> Int:",               # 4
    "    return meta_admit_select(code)",                                # 5
    "",                                                                  # 6
    "def meta_iterimp_renew_address() -> Int:",                          # 7 the b7ffdccac3^ case (job 0102)
    "    var entry: NativeDescriptorCall = meta_iterimp_renew_v1",       # 8
    "    return Int(UnsafePointer(to=entry).bitcast[Int]()[])",          # 9 silent: entry is a local
    "",                                                                  # 10
    "def leaf_entry(code: Int) raises -> Int:",                          # 11
    "    return code",                                                   # 12
    "",                                                                  # 13
    "def leaf_address() -> Int:",                                        # 14
    "    var entry: NativeDescriptorCall = leaf_entry",                  # 15 silent: leaf_entry reaches nothing
    "    var local_value = 3",                                           # 16
    "    var copy = local_value",                                        # 17 silent: a local
    "    return Int(UnsafePointer(to=entry).bitcast[Int]()[])",          # 18
    "",                                                                  # 19
    "def cast_address() -> Int:",                                        # 20
    "    return Int(bitcast[DType.int64](meta_iterimp_renew_v1))",       # 21 the bitcast form
]
SELECT = ("from model_selection.meta_admit_search import meta_iterimp_renew_address, cast_address\n"
          "\n"
          "def meta_admit_select(code: Int) raises -> Int:\n"
          "    return _admit_iterimp(code)\n"
          "\n"
          "def _admit_iterimp(code: Int) raises -> Int:\n"
          "    return meta_iterimp_renew_address() + cast_address() + code\n")


def test_address_taken_inside_its_own_call_cycle(tmp_path):
    files = {"src/core/native_descriptor_abi.mojo": "comptime NativeDescriptorCall = def(Int) raises -> Int\n",
             "src/model_selection/meta_admit_search.mojo": "\n".join(SEARCH) + "\n",
             "src/model_selection/meta_admit_select.mojo": SELECT}
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    infos = [lint.parse(rel, text) for rel, text in sorted(files.items())]
    found = [f for f in lint.check(infos) if f[2] == "address-cycle"]
    assert [(f[1], f[3]) for f in found] == [(8, "meta_iterimp_renew_v1"), (21, "meta_iterimp_renew_v1")]
    assert "meta_iterimp_renew_v1 -> meta_admit_select -> _admit_iterimp -> meta_iterimp_renew_address" in found[0][4]
    assert lint.check(infos) == found  # nothing else in these files is reported


CYCLE_A = ("from fam.b import g_arg, g_kw, g_ret, g_param, g_tern, g_list\n"   # 1
           "\n"                                                                # 2
           "def f() raises:\n"                                                 # 3
           "    g_arg()\n"                                                     # 4
           "    g_kw()\n"                                                      # 5
           "    g_ret()\n"                                                     # 6
           "    g_param()\n"                                                   # 7
           "    g_tern()\n"                                                    # 8
           "    g_list()\n"                                                    # 9
           "\n"                                                                # 10
           "def k():\n"                                                        # 11
           "    pass\n")                                                       # 12
CYCLE_B = ("from fam.a import f, k\n"                                          # 1
           "\n"                                                                # 2
           "def g_arg() raises:\n"                                             # 3
           "    var r = Ref(f, 0)\n"                                           # 4 the job 0104 form: EntryRef(f, 0)
           "\n"                                                                # 5
           "def g_kw() raises:\n"                                              # 6
           "    member_late_publish(KEY, entry=f)\n"                           # 7 a keyword's value
           "\n"                                                                # 8
           "def g_ret() raises -> Call:\n"                                     # 9
           "    return f\n"                                                    # 10
           "\n"                                                                # 11
           "def g_param() raises:\n"                                           # 12
           "    var e: Call = f[Int, Pair[Int, Int]]\n"                        # 13 a parametric instantiation
           "\n"                                                                # 14
           "def g_tern(c: Bool) raises:\n"                                     # 15
           "    var e: Call = k if c else f\n"                                 # 16
           "\n"                                                                # 17
           "def g_list() raises:\n"                                            # 18
           "    var es = [k,\n"                                                # 19
           "              f]\n"                                                # 20 an element on a continued line
           "\n"                                                                # 21
           "def h():\n"                                                        # 22
           "    var r = Ref(k, 0)\n"                                           # 23 silent: k reaches nothing
           "    var s = Ref(f(), 0)\n"                                         # 24 silent: a call, not a value
           "    return k\n")                                                   # 25 silent


def test_address_taken_as_an_argument_and_every_other_value_form(tmp_path):
    """wave49-core-causes entry 3: a function name passed as a call argument (EntryRef(ensemble_member_v2, 0), the form
    of every route row) is a take; so are a keyword's value, `return f`, `= f[P]`, a ternary arm and a list element."""
    found = run(tmp_path, {"src/fam/a.mojo": CYCLE_A, "src/fam/b.mojo": CYCLE_B}, rules={"address-cycle"})
    assert [(f[0], f[1], f[3]) for f in found] == [("fam/b.mojo", ln, "f") for ln in (4, 7, 10, 13, 16, 20)]
    infos = [lint.parse(rel, text) for rel, text in (("src/fam/a.mojo", CYCLE_A), ("src/fam/b.mojo", CYCLE_B))]
    messages = {f[1]: f[4] for f in lint.check(infos) if f[2] == "address-cycle"}
    assert "f -> g_arg" in messages[4] and "f -> g_list" in messages[20]


def test_address_cycle_has_no_search_bound(tmp_path):
    """The old search stopped at 40 levels and passed the take; the reach is now exact at any depth."""
    depth = 60
    files = {"src/fam/top.mojo": "from fam.c0 import c0\n\ndef f() raises:\n    c0()\n"}
    for i in range(depth):
        nxt = (f"from fam.c{i + 1} import c{i + 1}\n", f"    c{i + 1}()\n") if i + 1 < depth else \
              ("from fam.top import f\n", "    var r = Ref(f, 0)\n")
        files[f"src/fam/c{i}.mojo"] = f"{nxt[0]}\ndef c{i}() raises:\n{nxt[1]}"
    found = run(tmp_path, files, rules={"address-cycle"})
    assert [(f[0], f[1], f[3]) for f in found] == [(f"fam/c{depth - 1}.mojo", 4, "f")]


def test_allow_list_matches_reports_stale_and_malformed():
    allow, bad = lint.read_allow("# comment\n"
                                 "fam/u.mojo:unknown-name:FOO  # compiles: proved by job 0110\n"
                                 "fam/u.mojo:unknown-name:GONE  # stale\n"
                                 "fam/u.mojo:raises:f/g\n")
    assert bad == ["fam/u.mojo:raises:f/g"]
    found = [("src/fam/u.mojo", 3, "unknown-name", "FOO", "m"), ("src/fam/u.mojo", 4, "unknown-name", "BAR", "m")]
    unlisted, stale = lint.judge(found, allow)
    assert unlisted == [found[1]]
    assert stale == [("fam/u.mojo", "unknown-name", "GONE")]
    assert lint.judge(found, allow, paths={"other/x.mojo"})[1] == []  # --changed-since: stale lines of changed files


def test_parse_all_uses_the_pool_and_walks_a_fixture_tree(tmp_path):
    files = {"src/core/member_abi.mojo": ABI, "src/svm/k.mojo": "def f() -> Int:\n    return MEMBER_GIL_FREE\n",
             "tests/native/t.mojo": "def main():\n    pass\n", "bench/b.mojo": "def x():\n    pass\n"}
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    paths = lint.tracked(tmp_path)
    assert paths == ["src/core/member_abi.mojo", "src/svm/k.mojo", "tests/native/t.mojo"]
    found = lint.check(lint.parse_all(tmp_path, paths, workers=2))
    assert [(f[0], f[2], f[3]) for f in found] == [("src/svm/k.mojo", "unknown-name", "MEMBER_GIL_FREE")]


def test_repository_allow_list_is_well_formed():
    _allow, bad = lint.read_allow((ROOT / lint.ALLOW).read_text())
    assert bad == []
