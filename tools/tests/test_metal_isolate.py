# SPDX-License-Identifier: Apache-2.0
"""tools/ops/metal_isolate.py: the diagnostic Metal compile (lane w945, 2026-12-26). Pure functions and one run over a
fake compile: nothing is staged from the tree or compiled, and no Apple tool runs."""
import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "ops"))
import metal_isolate as MI  # noqa: E402

ROUTE = "def fn_%s_route(table: String) raises -> FunctionRoute:\n    pass\n"


@pytest.fixture
def tree(tmp_path):
    """A source tree of one unit with two function tables, a member table and one seam answer."""
    src = tmp_path / "src"
    files = {
        "fam/function_rows_one.mojo": ROUTE % "one",
        "fam/function_rows_two.mojo": ROUTE % "two",
        "fam/member_route_rows_m.mojo": "def m_route(family: Int, kind: Int,\n            mode: Int) raises -> MemberPlan:\n",
        "fam/seam.mojo": "def seam_answer(seam: Int, aa: Int) raises -> Bool:\n    pass\n",
        "fam/more.mojo": ("def work[DEVICE: Bool](a: Int, b: Int):\n    pass\n\n\ndef held(mut a: Int):\n    pass\n\n\n"
                          "def odd(a: Float64, b: Bool) -> String:\n    pass\n"),
        "capi/split/unit_u.mojo": "from fam.seam import seam_answer\nfrom core.split_hooks_u import split_hooks_answer\n",
    }
    for rel, text in files.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(text)
    m = {"units": [{"unit": "u", "root": "capi/split/unit_u.mojo", "member_rows": ["fam/member_route_rows_m.mojo"],
                    "function_rows": ["fam/function_rows_one.mojo", "fam/function_rows_two.mojo"]}]}
    return src, m


def test_the_parts_are_the_routes_and_the_seam_answers_and_not_the_staged_hooks(tree):
    src, m = tree
    assert MI.parts_of(m, "u", src) == {
        "one": "fam.function_rows_one:fn_one_route", "two": "fam.function_rows_two:fn_two_route",
        "m": "fam.member_route_rows_m:m_route", "seam": "fam.seam:seam_answer"}
    with pytest.raises(ValueError, match="no unit x"):
        MI.parts_of(m, "x", src)


def test_a_choice_of_parts(tree):
    src, m = tree
    parts = MI.parts_of(m, "u", src)
    assert MI.chosen(parts, [], [], []) is None  # the unit's own root, unchanged
    assert MI.chosen(parts, ["two"], [], []) == [parts["two"]]
    assert MI.chosen(parts, [], ["two", "m"], []) == [parts["one"], parts["seam"]]
    assert MI.chosen(parts, [], [], ["a.b:c"]) == ["a.b:c"]
    with pytest.raises(ValueError, match="no such part: three"):
        MI.chosen(parts, ["three"], [], [])
    with pytest.raises(ValueError, match="give one"):
        MI.chosen(parts, ["one"], ["two"], [])


def test_the_root_calls_every_chosen_function_and_hands_on_what_it_returns(tree):
    src, _m = tree
    text = MI.root_text(src, ["fam.function_rows_one:fn_one_route", "fam.member_route_rows_m:m_route",
                              "fam.seam:seam_answer", "fam.more:work[True]", "fam.more:odd"])
    assert "from core.split_unit import split_put_plan\nfrom core.split_unit_fn import split_put_function_route\n" in text
    # a route that is dropped leaves its kernels out of the built file: each goes to an address of the caller's
    assert "        split_put_function_route(w[unsafe_offset=1], fn_one_route(String(w[unsafe_offset=0])))\n" in text
    assert ("        split_put_plan(w[unsafe_offset=5], m_route(w[unsafe_offset=2], w[unsafe_offset=3], "
            "w[unsafe_offset=4]))\n") in text
    assert ("        w[unsafe_offset=8] = Int(seam_answer(w[unsafe_offset=6], w[unsafe_offset=7]))\n") in text
    assert "        work[True](w[unsafe_offset=9], w[unsafe_offset=10])\n" in text  # (returns nothing)
    assert "        _ = odd(Float64(w[unsafe_offset=11]), w[unsafe_offset=12] != 0)\n" in text
    assert text.count("@export") == 1
    for call, words in (("fam.more:held", "not one of Int"), ("fam.more:gone", "no plain `def gone`"),
                        ("fam.lost:f", "no file"), ("fam/more:work", "--call takes")):
        with pytest.raises(ValueError, match=words):
            MI.root_text(src, [call])


def test_the_interpolation_kernels_are_chosen_by_number():
    assert MI.cells_of("") == []
    assert MI.cells_of("0-2,72,39") == [0, 1, 2, 39, 72]  # (39 is IC_RBF_ROW + 2)
    # (every number to the last, 138 until the AAA columns, the transposed interpolants and the neighbourhoods' members of
    # 2026-12-28; 151 and 155 are IC_RBF_PULL + 1 and IC_RBF_REACH + 2)
    assert len(MI.cells_of("0-162")) == 163 and MI.cells_of("151,155") == [151, 155]
    for word in ("163", "3-1", "x"):
        with pytest.raises(ValueError):
            MI.cells_of(word)
    text = MI.root_text(MI.SRC, [], [5, 72])
    assert "from interpolate.run import InterpRun\nfrom interpolate.words import InterpArgs\n" in text
    assert "        launches.run[5](" in text and "        launches.run[72](" in text and text.count(".run[") == 2
    assert text.index("launches.run[72]") < text.index("launches.finish()")


def test_every_part_of_the_real_decomposition_unit_has_a_root():
    # lane w981 (2026-12-28): the unit keeps its members and their own functions; the linear algebra tables, the
    # interpolation table and the graph table are units of their own, each with its parts
    m = MI.capi_split.load_map()
    parts = MI.parts_of(m, "decomposition")
    assert {"f3b", "f7", "fam2e", "pca_ops_unit", "umap_ops_unit"} <= set(parts)
    assert not {"f3a", "tridiag", "eig_general", "linalg_matrix", "sparse_direct", "interpolate", "graph"} & set(parts)
    text = MI.root_text(MI.SRC, list(parts.values()))
    assert "_ = " not in text  # every one hands its result on
    assert text.count("split_put_function_route(") == 2
    cut = {"linalgfn": {"f3a", "tridiag", "eig_general", "linalg_matrix", "sparse_direct"},
           "interpolate": {"interpolate"}, "graphfn": {"graph"}}
    for unit, tables in cut.items():
        held = MI.parts_of(m, unit)
        assert set(held) == tables, unit
        assert MI.root_text(MI.SRC, list(held.values())).count("split_put_function_route(") == len(tables), unit


def test_a_run_is_refused_where_something_ships(tmp_path):
    out = tmp_path / "out"
    assert MI.refusal(out, {}, "darwin") == ""
    assert "macOS only" in MI.refusal(out, {}, "linux")
    assert "hosted runner" in MI.refusal(out, {"GITHUB_ACTIONS": "true"}, "darwin")
    assert "unit store" in MI.refusal(tmp_path / "unit-store-apple" / "metal", {}, "darwin")
    assert "inside the checkout" in MI.refusal(MI.REPO / "build" / "capi", {}, "darwin")
    out.mkdir()
    (out / "units.json").write_text("{}")
    assert "not a directory of this tool" in MI.refusal(out, {}, "darwin")
    (out / MI.MARKER).write_text(MI.MARKER_TEXT)
    assert MI.refusal(out, {}, "darwin") == ""


def test_the_kernels_macos_is_the_stated_one_unless_the_flag_asks_for_the_sdks(tmp_path):
    given = {"PATH": "/bin", "MACOSX_DEPLOYMENT_TARGET": "11.0"}
    env = MI.compile_environment(given, tmp_path / "c.txt", tmp_path / "tmp", False)
    assert env["MACOSX_DEPLOYMENT_TARGET"] == MI.macos_floor.METAL_MINIMUM_MACOS
    assert env["CC_PRINT_OPTIONS"] == "1" and env["CC_PRINT_OPTIONS_FILE"] == str(tmp_path / "c.txt")
    assert env["TMPDIR"] == str(tmp_path / "tmp")
    assert "MACOSX_DEPLOYMENT_TARGET" not in MI.compile_environment(given, tmp_path / "c.txt", tmp_path, True)
    assert given == {"PATH": "/bin", "MACOSX_DEPLOYMENT_TARGET": "11.0"}


def test_a_kernels_file_outlives_its_deletion_and_what_is_written_after_it_was_seen(tmp_path):
    temporary, kept = tmp_path / "tmp", tmp_path / "kernels"
    temporary.mkdir()
    kept.mkdir()
    one = temporary / "kernel-1..air"
    one.write_bytes(b"")  # seen while still empty
    MI.keep_kernels(temporary, kept)
    with one.open("r+b") as fh:
        fh.write(b"AIR")
    (temporary / "kernel-1..metallib").write_bytes(b"")
    MI.keep_kernels(temporary, kept)
    one.unlink()
    assert [p.name for p in kept.iterdir()] == ["kernel-1..air"] and (kept / "kernel-1..air").read_bytes() == b"AIR"
    (temporary / "new").write_bytes(b"other")
    (temporary / "new").rename(one)  # another file under the same name
    MI.keep_kernels(temporary, kept)
    assert (kept / "kernel-1..air").read_bytes() == b"other"


def test_the_commands_are_counted_without_their_headings_and_the_last_one_reads_the_kept_file(tmp_path):
    text = ('[Logging clang options]\n "/t/bin/air-lld" "-o" "/T/kernel-a..metallib" "/T/kernel-b..air" "/x/rt.a"\n')
    assert MI.linked_commands(text * 3) == [text.splitlines()[1].strip()] * 3
    command = MI.linked_commands(text)[0]
    assert MI.replay_text(command, tmp_path, tmp_path) == ""  # not kept
    names = [b"core_soft_mul6A_97d52663d5c8bb0e", b"x_ipk_kernel_S6A_fd73fe623432049a", b"24"]
    (tmp_path / "kernel-b..air").write_bytes(b"\0" + b"".join(names) + b"\0")  # (as Mojo writes them: no separator)
    # (the replay holds the compile slot, so the memory watcher sees it: lane w952)
    assert MI.replay_text(command, tmp_path, tmp_path).splitlines()[-1] == (
        'bash "%s" "/t/bin/air-lld" "-o" "%s/replay.metallib" "%s/kernel-b..air" "/x/rt.a"'
        % (MI.REPO / "tools" / "compile_slot.sh", tmp_path, tmp_path))
    assert MI.kernel_names(tmp_path / "kernel-b..air") == ["x_ipk_kernel_S6A_fd73fe623432049a"]


def test_the_cells_stand_alone(tree, tmp_path, monkeypatch):
    src, m = tree
    (src / "interpolate").mkdir()
    (src / "interpolate" / "words.mojo").write_text("comptime IC_ONE = 5  # one\n")
    monkeypatch.setattr(MI.capi_split, "load_map", lambda: m)
    for given in (dict(parts=["one"]), dict(without=["one"]), dict(call=["fam.seam:seam_answer"])):
        args = MI.argparse.Namespace(**dict(dict(unit="u", mode="identical", out_dir=str(tmp_path / "out"), parts=[],
                                                 without=[], call=[], cells="5", sdk_minimum=False), **given))
        with pytest.raises(ValueError, match="nothing else"):  # a part reaches every cell, whatever the numbers say
            MI.run(args, src)
    assert not (tmp_path / "out").exists()


def test_no_product_build_step_names_this_tool():
    assert "tools/ops/metal_isolate.py" not in MI.capi_split.KEY_BUILD
    for rel in ("tools/ops/capi_split.py", "tools/ops/capi_build.sh", "tools/compile_slot.sh", "tools/ops/unit_store.py",
                "tools/ops/apple_release_build.sh"):
        assert "metal_isolate" not in (MI.REPO / rel).read_text(), rel


@pytest.mark.parametrize("case", ["passes", "fails", "fails at the SDK's", "compiles no kernel"])
def test_a_run_reports_the_failing_kernel_and_says_when_it_proves_nothing(tree, tmp_path, monkeypatch, capsys, case):
    src, m = tree
    fails, sdk_minimum = case.startswith("fails"), case.endswith("SDK's")
    out, db, seen = tmp_path / "out", tmp_path / "crashdb", {}
    (db / "completed").mkdir(parents=True)
    (db / "completed" / "old.dmp").write_text("")

    def staged(_m, dest):
        (dest / "capi" / "split").mkdir(parents=True)
        return [("front", "capi/front.mojo"), ("u", "capi/split/unit_u.mojo")]

    def compiled(where, _name, root, library, flags, _jobs, log, slot, _pixi):
        seen.update(root=root, slot=slot, flags=flags, macos=MI.os.environ.get("MACOSX_DEPLOYMENT_TARGET"),
                    text=(where / root).read_text())
        if case == "compiles no kernel":
            library.write_bytes(b"no kernel")
            return 0, 3, 1.0, {}
        air = Path(MI.os.environ["TMPDIR"]) / "kernel-2..air"
        air.write_bytes(b"\0last_kernel6A_00112233445566ff\0")
        MI.keep_kernels(air.parent, out / "kernels")  # (what the run's thread does while the link runs)
        air.unlink()
        Path(MI.os.environ["CC_PRINT_OPTIONS_FILE"]).write_text(
            '[Logging clang options]\n "/t/air-lld" "-o" "/T/kernel-3..metallib" "%s"\n' % air)
        if fails:
            log.write_text("a/unit_u.mojo:1:1: error: Metal Compiler failed\n")
            (db / "completed" / "new.dmp").write_text("")
            return 1, 3, 1.0, {}
        text = b"air64-apple-macosx15.0.0"
        size = 88 + len(text)
        library.write_bytes(b"MTLB" + b"\0" * 12 + struct.pack("<Q", size) + b"\0" * 64 + text)
        return 0, 3, 1.0, {}

    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "11.0")
    for name in ("CC_PRINT_OPTIONS", "CC_PRINT_OPTIONS_FILE", "TMPDIR"):
        monkeypatch.setenv(name, "")  # (the run sets them; put back after the test)
    monkeypatch.setattr(MI, "CRASH_DB", db)
    monkeypatch.setattr(MI.capi_split, "load_map", lambda: m)
    monkeypatch.setattr(MI.capi_split, "stage", staged)
    monkeypatch.setattr(MI.capi_split, "target_flags", lambda target, mode: [target, mode])
    monkeypatch.setattr(MI.capi_split, "compile_one", compiled)
    monkeypatch.setattr(MI.subprocess, "run", lambda *a, **k: None)
    args = MI.argparse.Namespace(unit="u", mode="identical", out_dir=str(out), parts=["one"], without=[], call=[],
                                 cells="", sdk_minimum=sdk_minimum)
    assert MI.run(args, src) == {"passes": 0, "compiles no kernel": 3}.get(case, 1)
    assert seen["root"] == MI.DIAG_ROOT and "fn_one_route" in seen["text"] and "fn_two_route" not in seen["text"]
    assert seen["slot"] is False and seen["flags"] == ["metal", "identical"]
    assert seen["macos"] == (None if sdk_minimum else MI.macos_floor.METAL_MINIMUM_MACOS)
    doc = json.loads((out / "result.json").read_text())
    said = capsys.readouterr().out
    assert doc["kernels_linked"] == doc["kept_files"] == (0 if case == "compiles no kernel" else 1)
    assert ("NO KERNEL COMPILED" in said) == (case == "compiles no kernel")
    if fails:
        assert doc["crash_reports"] == [str(db / "completed" / "new.dmp")]
        assert doc["failing_kernel"] == ["last_kernel6A_00112233445566ff"] and "last_kernel6A_00112233445566ff" in said
        assert str(out / "kernels" / "kernel-2..air") in (out / "replay.sh").read_text()
    else:
        assert doc["crash_reports"] == [] and not (out / "replay.sh").exists()
    if case == "passes":
        assert doc["metal_libraries"] == 1 and doc["macos"] == {"15.0.0": 1}


# ---------------------------------------------------------------- lane w952: one prep kernel, and a compile the watcher ended


@pytest.fixture
def prep_tree(tree):
    """`tree` with the files a prep op's expression and a prep unit function are looked up in."""
    src, m = tree
    files = {
        "x_prep/stats_ktests.mojo": ("comptime SK_DIST = 5\n\n\n@always_inline\n"
                                     "def _ppf_value[DIST: Int](t: Int, f: FP, q: IP):\n    pass\n"),
        "core/special_tails_eval.mojo": "comptime ST_MORE = 13\ncomptime ST_MORE_OTHER = 1\n",
        "core/contin_d64.mojo": "comptime CONT_SKEWNORM = 33\n",
    }
    for rel, text in files.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(text)
    m["units"].append({"unit": "prep", "root": "capi/split/unit_u.mojo", "member_rows": [], "function_rows": []})
    return src, m


def test_an_expressions_names_come_from_the_first_module_that_defines_them(prep_tree):
    src, _m = prep_tree
    assert MI.expression_imports(src, "SK_DIST + 2 * (ST_MORE + CONT_SKEWNORM)") == {
        "x_prep.stats_ktests": {"SK_DIST"}, "core.special_tails_eval": {"ST_MORE"}, "core.contin_d64": {"CONT_SKEWNORM"}}
    assert MI.expression_imports(src, "46, True") == {}  # (numbers and the two words of a Bool are no names)
    # a module given first is read first
    (src / "fam" / "names.mojo").write_text("comptime ST_MORE = 1\n")
    assert MI.expression_imports(src, "ST_MORE", ("fam.names",) + MI.NAME_MODULES) == {"fam.names": {"ST_MORE"}}
    for text, words in (("SK_GONE + 1", "`SK_GONE` is defined in none"), ("", "no expression"), ("a; b", "no expression"),
                        ("__import__('os')", "no expression")):
        with pytest.raises(ValueError, match=words):
            MI.expression_imports(src, text)


def test_the_root_launches_one_prep_kernel_by_its_op_word_and_one_unit_function_alone(prep_tree):
    src, _m = prep_tree
    text = MI.root_text(src, [], [], ["SK_DIST + ST_MORE + CONT_SKEWNORM"],
                        ["x_prep.stats_ktests:_ppf_value[ST_MORE + CONT_SKEWNORM]"])
    for line in ("from core.contin_d64 import CONT_SKEWNORM\n", "from core.special_tails_eval import ST_MORE\n",
                 "from max.gpu import block_dim, block_idx, thread_idx\n", "from x_prep.common import FP, IP\n",
                 "from x_prep.launch import _launch_kind\n", "from x_prep.stats_ktests import SK_DIST, _ppf_value\n",
                 "from x_prep.store_slot import x_prep_ctx\n"):
        assert line in text, line
    # the product's own launch of that word: the kernel and the grid are the product's
    assert "        _launch_kind[SK_DIST + ST_MORE + CONT_SKEWNORM](ctx, f, q, 1)\n" in text
    # a unit function alone: a kernel written here, launched once
    assert ("def diag_kernel_0(f: FP, q: IP, total: Int32):\n"
            "    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)\n    if t < Int(total):\n"
            "        _ppf_value[ST_MORE + CONT_SKEWNORM](t, f, q)\n") in text
    assert "        ctx.enqueue_function[diag_kernel_0](f, q, Int32(1), grid_dim=1, block_dim=128)\n" in text
    assert text.index("def diag_kernel_0") < text.index("@export") < text.index("var ctx = x_prep_ctx()")
    assert text.count("@export") == 1 and text.count("var ctx = ") == 1
    only = MI.root_text(src, [], [], ["7"])
    assert "max.gpu" not in only and "diag_kernel" not in only and "_launch_kind[7](ctx, f, q, 1)" in only
    for unit_fn, words in (("x_prep.stats_ktests:_gone[1]", "no plain `def _gone`"), ("x_prep.lost:f", "no file"),
                           ("x_prep/stats_ktests:_ppf_value", "--prep-unit-fn takes"),
                           ("x_prep.stats_ktests:_ppf_value[SK_GONE]", "`SK_GONE` is defined in none")):
        with pytest.raises(ValueError, match=words):
            MI.root_text(src, [], [], [], [unit_fn])


def test_the_real_tree_names_the_kernel_of_one_distribution():
    text = MI.root_text(MI.SRC, [], [], ["SK_DIST + ST_MORE + CONT_SKEWNORM"],
                        ["x_prep.stats_rows:_ppf_value[AllLaws, ST_MORE + CONT_SKEWNORM]"])
    assert "from x_prep.stats_ktests import SK_DIST\n" in text and "from x_prep.stats_rows import _ppf_value\n" in text
    # the codes stand in their leaf and the law is read through the table of every law, a struct (lane w969)
    assert "from core.law_codes import ST_MORE\n" in text and "from core.contin_d64 import CONT_SKEWNORM\n" in text
    assert "from core.law_all import AllLaws\n" in text
    # x_prep/launch.mojo still has the launch this root calls, with these parameters (lane w956: out of x_prep/device.mojo,
    # which names no stage kernel any more)
    launch = (MI.SRC / "x_prep" / "launch.mojo").read_text()
    assert "def _launch_kind[K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:" in launch
    assert "_launch_kind" not in (MI.SRC / "x_prep" / "device.mojo").read_text().replace("`_launch_kind`", "")
    assert "def x_prep_ctx() raises -> DeviceContext:" in (MI.SRC / "x_prep" / "store_slot.mojo").read_text()


def test_one_prep_kernel_stands_alone_and_is_a_kernel_of_unit_prep(prep_tree, tmp_path, monkeypatch):
    src, m = prep_tree
    monkeypatch.setattr(MI.capi_split, "load_map", lambda: m)
    base = dict(mode="identical", out_dir=str(tmp_path / "out"), parts=[], without=[], call=[], cells="",
                sdk_minimum=False, prep_op=[], prep_unit_fn=[], names_from=[])
    for given, words in ((dict(unit="prep", prep_op=["7"], call=["fam.seam:seam_answer"]), "nothing else"),
                         (dict(unit="u", prep_op=["7"]), "give --unit prep"),
                         (dict(unit="u", prep_unit_fn=["x_prep.stats_ktests:_ppf_value[1]"]), "give --unit prep")):
        with pytest.raises(ValueError, match=words):
            MI.run(MI.argparse.Namespace(**dict(base, **given)), src)
    assert not (tmp_path / "out").exists()
    args = MI.argparse.Namespace(**dict(base, unit="prep", prep_op=[" 7 "], prep_unit_fn=["a.b:c[1]"]))
    assert MI.describe(args, None) == "prep op 7 prep unit function a.b:c[1]"
    assert MI.describe(MI.argparse.Namespace(**dict(base, unit="prep")), None) == "the unit's own root"


def test_a_compile_never_runs_with_the_watcher_off_or_outside_the_slot(tmp_path):
    assert "memory watcher is off" in MI.refusal(tmp_path / "out", {"MOJOLEARN_COMPILE_GUARD": "0"}, "darwin")
    assert MI.refusal(tmp_path / "out", {"MOJOLEARN_COMPILE_GUARD": "1"}, "darwin") == ""
    above = {30: (20, "python3 metal_isolate.py --slot-held"), 20: (10, "bash /r/tools/compile_slot.sh python3 x"),
             10: (1, "zsh")}
    assert MI.slot_above(30, above.get) is True
    assert MI.slot_above(10, above.get) is False
    alone = {30: (10, "python3 metal_isolate.py --slot-held"), 10: (1, "zsh")}
    assert MI.slot_above(30, alone.get) is False
    assert MI.slot_above(30, lambda pid: (pid, "loop")) is False  # (ends: a bound on the levels)


def test_the_functions_only_the_failing_kernel_holds_name_it(tmp_path):
    shared = b"core_soft_mul6A_97d52663d5c8bb0e"
    (tmp_path / "kernel-a..air").write_bytes(b"\0" + shared + b"core_tail6A_0000000000000001x_st_kernel_S6A_00000000000000aa\0")
    (tmp_path / "kernel-b..air").write_bytes(b"\0" + shared + b"core_tail6A_0000000000000002core_skew_step6A_00000000000000bb"
                                             b"x_st_kernel_S6A_00000000000000cc\0")
    # one function reads the same in two kernels whatever its compile-time parameters' hash
    assert MI.function_stems(tmp_path / "kernel-a..air") == {"core_soft_mul6A", "core_tail6A", "x_st_kernel_S6A"}
    assert MI.functions_only_in(tmp_path / "kernel-b..air", [tmp_path / "kernel-a..air"]) == ["core_skew_step6A"]
    assert MI.functions_only_in(tmp_path / "kernel-b..air", []) == ["core_skew_step6A", "core_soft_mul6A", "core_tail6A",
                                                                   "x_st_kernel_S6A"]


def test_a_linkers_command_as_ps_prints_it_is_replayed_on_the_kept_file_inside_the_slot(tmp_path):
    kernel = tmp_path / "kernels" / "kernel-7c..air"
    command = "/t/metal/current/bin/air-lld -arch air64_v27 -o /T/kernel-9c..metallib /T/kernel-7c..air /x/rt.a -mllvm -x=false"
    text = MI.replay_of_process(command, kernel, tmp_path)
    assert text.startswith("#!/bin/bash\n") and "never run the command below any other way" in text
    assert text.splitlines()[-1] == (
        'bash "%s" "/t/metal/current/bin/air-lld" "-arch" "air64_v27" "-o" "%s/replay.metallib" "%s" "/x/rt.a" "-mllvm" '
        '"-x=false"' % (MI.REPO / "tools" / "compile_slot.sh", tmp_path, kernel))
    assert MI.replay_of_process("/t/bin/mojo build -o /T/x.dylib root.mojo", kernel, tmp_path) == ""
    assert MI.replay_of_process("/t/bin/air-lld -o /T/x.metallib", kernel, tmp_path) == ""
    assert MI.replay_of_process("", kernel, tmp_path) == ""


def _ended_run(out, record_dir, largest):
    """What a run leaves when the watcher ends it: two kept kernels, the second still in the temporary directory, one
    logged command, no result; and the watcher's record. Returns the record."""
    for directory in (out / "kernels", out / "tmp", record_dir):
        directory.mkdir(parents=True, exist_ok=True)
    (out / "kernels" / "kernel-1..air").write_bytes(b"\0core_soft_mul6A_97d52663d5c8bb0ex_st_kernel_S6A_00000000000000aa\0")
    grown = b"\0core_soft_mul6A_97d52663d5c8bb0ecore_skew_step6A_00000000000000bbx_st_kernel_S6A_00000000000000cc\0"
    (out / "kernels" / "kernel-2..air").write_bytes(grown)
    (out / "tmp" / "kernel-2..air").write_bytes(grown)
    (out / "metal-commands.txt").write_text(
        '[Logging clang options]\n "/t/air-lld" "-o" "%s/tmp/kernel-8..metallib" "%s/tmp/kernel-1..air"\n'
        '[Logging clang options]\n "/t/air-lld" "-o" "%s/tmp/kernel-9..metallib" "%s/tmp/kernel-2..air"\n' % ((out,) * 4))
    record = record_dir / "guard-20261226-200828.txt"
    record.write_text("compile_memory_guard: ENDED the compile: Metal tool air-lld (pid 35305) holds 4.1 GiB, limit 4.0\n"
                      "largest process: %s\nfree memory level: 73 percent; tree: 35305 \n" % largest)
    return record


@pytest.mark.parametrize("case", ["the linker's line", "the compile's size"])
def test_a_run_the_watcher_ended_names_the_kernel_in_the_linkers_hands(tmp_path, capsys, case):
    out = tmp_path / "out"
    largest = ("4272320 /t/bin/air-lld -arch air64_v27 -o %s/tmp/kernel-9..metallib %s/tmp/kernel-2..air -mllvm -x" % (out, out)
               if case == "the linker's line" else "9000000 /t/bin/mojo build -j 1 root.mojo")
    record = _ended_run(out, tmp_path / "guard", largest)
    assert MI.ended_by_watcher(out, record, 143, "prep: the unit's own root", ["/db/new.dmp"]) == 1
    doc = json.loads((out / "result.json").read_text())
    assert doc["grew"] is True and doc["rc"] == 143 and doc["watcher_record"] == str(record)
    assert doc["watcher_reason"] == "Metal tool air-lld (pid 35305) holds 4.1 GiB, limit 4.0"
    assert doc["kernel_files"] == ["kernel-2..air"] and doc["failing_kernel"] == ["x_st_kernel_S6A_00000000000000cc"]
    assert doc["functions_only_in_it"] == ["core_skew_step6A"] and doc["kernels_linked"] == 2 and doc["kept_files"] == 2
    assert (out / "failing-functions.txt").read_text() == "core_skew_step6A\n"
    replay = (out / "replay.sh").read_text()
    assert 'bash "%s" "/t/' % (MI.REPO / "tools" / "compile_slot.sh") in replay
    assert '"%s"' % (out / "kernels" / "kernel-2..air") in replay and '"%s"' % (out / "replay.metallib") in replay
    said = capsys.readouterr().out
    assert "rc=143 grew=1 seg=1;" in said and "prep: the unit's own root" in said
    assert "x_st_kernel_S6A_00000000000000cc (kernel-2..air)" in said and "core_skew_step6A" in said
    assert "bash %s" % (out / "replay.sh") in said


def test_two_kernel_files_left_and_no_linkers_line_the_last_command_says_which(tmp_path):
    out = tmp_path / "out"
    record = _ended_run(out, tmp_path / "guard", "9000000 /t/bin/mojo build -j 1 root.mojo")
    for where in ("kernels", "tmp"):  # (its name sorts after the one in the linker's hands)
        (out / where / "kernel-7..air").write_bytes(b"\0x_st_kernel_S6A_00000000000000dd\0")
    assert MI.ended_by_watcher(out, record, 143, "prep") == 1
    doc = json.loads((out / "result.json").read_text())
    assert doc["kernel_files"] == ["kernel-7..air", "kernel-2..air"]
    assert doc["failing_kernel"] == ["x_st_kernel_S6A_00000000000000cc"]
    assert "kernel-2..air" in (out / "replay.sh").read_text()


def test_a_run_the_watcher_ended_before_any_kernel_says_so(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "guard").mkdir()
    record = tmp_path / "guard" / "guard-1.txt"
    record.write_text("compile_memory_guard: ENDED the compile: the compile holds 9.8 GiB, limit 9.6\n"
                      "largest process: 9000000 /t/bin/mojo build root.mojo\n")
    assert MI.ended_by_watcher(out, record, 137, "prep: the unit's own root") == 1
    doc = json.loads((out / "result.json").read_text())
    assert doc["grew"] is True and doc["kernel_files"] == [] and doc["failing_kernel"] == [] and doc["kept_files"] == 0
    assert not (out / "replay.sh").exists()
    assert "no kernel file of the linker's was kept" in capsys.readouterr().out


@pytest.mark.parametrize("case", ["ended by the watcher", "failed by itself", "another session's record", "passed"])
def test_the_process_outside_the_slot_reports_what_the_watcher_ended(prep_tree, tmp_path, monkeypatch, capsys, case):
    _src, m = prep_tree
    out, guard, db, started = tmp_path / "out", tmp_path / "guard", tmp_path / "crashdb", []
    guard.mkdir()
    (guard / "guard-old.txt").write_text("compile_memory_guard: ENDED the compile: an earlier one\n")

    class Done:
        returncode = {"ended by the watcher": 143, "passed": 0}.get(case, 1)

    def slot(command, **_kw):
        started.append(command)
        if case != "passed" and case != "failed by itself":
            largest = "4272320 /t/bin/air-lld -o %s/tmp/kernel-9..metallib %s/tmp/kernel-2..air" % (out, out)
            _ended_run(out, guard, largest)
        if case != "ended by the watcher":
            out.mkdir(exist_ok=True)
            (out / "result.json").write_text('{"rc": %d, "grew": false}\n' % Done.returncode)  # (the run's own last word)
        return Done()

    monkeypatch.setattr(MI, "GUARD_DIR", guard)
    monkeypatch.setattr(MI, "CRASH_DB", db)
    monkeypatch.setattr(MI, "refusal", lambda *a: "")
    monkeypatch.setattr(MI.capi_split, "load_map", lambda: m)
    monkeypatch.setattr(MI, "parts_of", lambda *a: {})
    monkeypatch.setattr(MI.subprocess, "run", slot)
    # (the size of a kept kernel is read with llvm-dis, a process of its own, where the machine has it: not one of the starts)
    monkeypatch.setattr(MI, "inlined_size", lambda *a: None)
    argv = ["--unit", "prep", "--out-dir", str(out), "--prep-op", "SK_DIST + 46"]
    assert MI.main(argv) == {"ended by the watcher": 1, "passed": 0}.get(case, 1)
    # the compile is started through the slot, by this file, with the tool's own word last
    assert len(started) == 1 and started[0][0] == "bash" and started[0][-1] == "--slot-held"
    assert Path(started[0][1]).samefile(MI.REPO / "tools" / "compile_slot.sh")
    assert Path(started[0][3]).samefile(MI.__file__)  # (the same file however the checkout is reached)
    said = capsys.readouterr().out
    doc = json.loads((out / "result.json").read_text())
    assert doc["grew"] is (case == "ended by the watcher")
    assert ("grew=1" in said) == (case == "ended by the watcher")
    if case == "ended by the watcher":
        assert "prep: prep op SK_DIST + 46" in said and doc["what"] == "prep: prep op SK_DIST + 46"


def test_a_run_ended_before_it_emptied_the_directory_leaves_the_earlier_result(prep_tree, tmp_path, monkeypatch, capsys):
    _src, m = prep_tree
    out, guard = tmp_path / "out", tmp_path / "guard"
    for directory in (out, guard):
        directory.mkdir()
    (out / "result.json").write_text('{"rc": 0, "grew": false}\n')

    class Done:
        returncode = 143

    def slot(_command, **_kw):
        (guard / "guard-new.txt").write_text("compile_memory_guard: ENDED the compile: free memory level 9 percent\n")
        return Done()

    monkeypatch.setattr(MI, "GUARD_DIR", guard)
    monkeypatch.setattr(MI, "CRASH_DB", tmp_path / "crashdb")
    monkeypatch.setattr(MI, "refusal", lambda *a: "")
    monkeypatch.setattr(MI.capi_split, "load_map", lambda: m)
    monkeypatch.setattr(MI.subprocess, "run", slot)
    assert MI.main(["--unit", "prep", "--out-dir", str(out), "--prep-op", "SK_DIST + 46"]) == 1
    assert "before it compiled anything" in capsys.readouterr().out
    assert json.loads((out / "result.json").read_text()) == {"rc": 0, "grew": False}


def test_the_tools_own_word_typed_by_hand_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(MI, "refusal", lambda *a: "")
    monkeypatch.setattr(MI, "slot_above", lambda pid: False)
    monkeypatch.setattr(MI, "run", lambda args: pytest.fail("compiled outside the slot"))
    assert MI.main(["--unit", "prep", "--out-dir", str(tmp_path / "out"), "--slot-held"]) == 2
    assert "REFUSING: --slot-held is this tool's own word" in capsys.readouterr().out


# ---------------------------------------------------------------- lane w953: a diagnostic-only file, a candidate as a patch


def test_a_diagnostic_file_no_unit_imports_is_copied_into_the_stage(tmp_path):
    src, stage = tmp_path / "src", tmp_path / "stage"
    (src / "fam").mkdir(parents=True)
    (stage / "fam").mkdir(parents=True)
    (src / "fam" / "diag.mojo").write_text("def one[A: Int, B: Int](t: Int, f: FP, q: IP):\n    pass\n")
    (src / "fam" / "held.mojo").write_text("the checkout's\n")
    (stage / "fam" / "held.mojo").write_text("as staged\n")
    named = ["fam.diag:one[1, 2]", "fam.diag:one[3, 4]", "fam.held:f", "fam.lost:g"]
    assert MI.stage_named(src, stage, named) == ["fam/diag.mojo"]  # once; the staged file and the missing one are left
    assert (stage / "fam" / "diag.mojo").read_text() == (src / "fam" / "diag.mojo").read_text()
    assert (stage / "fam" / "held.mojo").read_text() == "as staged\n"
    assert not (stage / "fam" / "lost.mojo").exists()


def test_a_candidate_is_patched_into_the_stage_only_and_one_that_does_not_apply_is_refused(tmp_path):
    stage = tmp_path / "stage"
    (stage / "core").mkdir(parents=True)
    (stage / "core" / "w.mojo").write_text("def a():\n    pass\n\n\ndef b():\n    pass\n")
    head = "--- a/core/w.mojo\n+++ b/core/w.mojo\n@@ -5,2 +5,3 @@\n+@no_inline\n"
    good, bad = tmp_path / "good.patch", tmp_path / "bad.patch"
    good.write_text(head + " def b():\n     pass\n")  # (the form of the lane's candidates: one line added above a def)
    bad.write_text(head + " def c():\n     pass\n")
    MI.patch_stage(stage, [str(good)])
    assert (stage / "core" / "w.mojo").read_text() == "def a():\n    pass\n\n\n@no_inline\ndef b():\n    pass\n"
    with pytest.raises(ValueError, match="does not apply to the stage"):
        MI.patch_stage(stage, [str(bad)])
    with pytest.raises(ValueError, match="no file"):
        MI.patch_stage(stage, [str(tmp_path / "none.patch")])
    args = MI.argparse.Namespace(unit="prep", cells="", prep_op=[], prep_unit_fn=["a.b:c"], stage_patch=[str(good)])
    assert MI.describe(args, None) == "prep unit function a.b:c with the stage patch good.patch"


LL = """; ModuleID = 'k'
define i64 @"round_1"(i64 %a) alwaysinline {
entry:
  %x = add i64 %a, 1
  ret i64 %x
}
define i64 @"mul_2"(i64 %a) alwaysinline {
  %r = call i64 @"round_1"(i64 %a)
  %s = call i64 @llvm.ctlz.i64(i64 %r, i1 false)
  ret i64 %s
}
define void @kernel_3(i64 %a) {
  %p = call i64 @"mul_2"(i64 %a)
  %q = call i64 @"mul_2"(i64 %p)
  %e = call i64 @elsewhere(i64 %q)
  ; a comment
  ret void
}
"""


def test_the_inlined_size_counts_a_function_once_for_every_site_that_reaches_it(tmp_path, monkeypatch):
    got = MI.inlined_size_of_text(LL)
    # round_1: 2; mul_2: 3 + round_1 = 5 (the intrinsic is an instruction, no call site); kernel_3: 4 + 2 x 5 + 1 = 15
    assert got["functions"] == 3 and got["call_sites"] == 4 and got["written"] == 9 and got["inlined"] == 15
    assert got["top"][0] == [6, 2, "mul_2"] and [4, 2, "round_1"] in got["top"] and [4, 1, "kernel_3"] in got["top"]
    assert MI.inlined_size_of_text("")["inlined"] == 0
    # no llvm-dis: the size is unknown and the run says so, nothing else changes
    monkeypatch.setattr(MI, "LLVM_DIS", str(tmp_path / "no-llvm-dis"))
    monkeypatch.delenv("MOJOLEARN_LLVM_DIS", raising=False)
    (tmp_path / "kernel-1..air").write_bytes(b"\0diag_kernel_06A_00112233445566ff\0")
    assert MI.inlined_size(tmp_path / "kernel-1..air") is None
    sizes, lines = MI.kernel_sizes(tmp_path)
    assert sizes == {"kernel-1..air": None} and "size unknown" in lines[0] and "diag_kernel_06A_00112233445566ff" in lines[0]
    # with a tool that prints the module, the line carries the size and marks one over the budget
    tool = tmp_path / "llvm-dis"
    tool.write_text("#!/bin/sh\ncat <<'EOF'\n%sEOF\n" % LL)
    tool.chmod(0o755)
    monkeypatch.setenv("MOJOLEARN_LLVM_DIS", str(tool))
    monkeypatch.setattr(MI, "INLINED_BUDGET", 10)
    sizes, lines = MI.kernel_sizes(tmp_path)
    assert sizes["kernel-1..air"]["inlined"] == 15 and "inlined=15 written=9" in lines[0] and "OVER THE BUDGET of 10" in lines[0]
