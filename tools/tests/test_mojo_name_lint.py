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
                           "from core.split_unit_map import SPLIT_UNIT_META\n"  # 8: generated by the split build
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
