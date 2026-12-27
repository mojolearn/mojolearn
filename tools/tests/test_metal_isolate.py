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
    assert len(MI.cells_of("0-138")) == 139
    for word in ("139", "3-1", "x"):
        with pytest.raises(ValueError):
            MI.cells_of(word)
    text = MI.root_text(MI.SRC, [], [5, 72])
    assert "from interpolate.run import InterpRun\nfrom interpolate.words import InterpArgs\n" in text
    assert "        launches.run[5](" in text and "        launches.run[72](" in text and text.count(".run[") == 2
    assert text.index("launches.run[72]") < text.index("launches.finish()")


def test_every_part_of_the_real_decomposition_unit_has_a_root():
    parts = MI.parts_of(MI.capi_split.load_map(), "decomposition")
    assert {"f3a", "f3b", "f7", "tridiag", "eig_general", "linalg_matrix", "sparse_direct", "interpolate", "fam2e",
            "pca_ops_unit"} <= set(parts)
    text = MI.root_text(MI.SRC, list(parts.values()))
    assert "_ = " not in text  # every one hands its result on
    assert text.count("split_put_function_route(") == 8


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
    assert MI.replay_text(command, tmp_path, tmp_path).splitlines()[-1] == (
        '"/t/bin/air-lld" "-o" "%s/replay.metallib" "%s/kernel-b..air" "/x/rt.a"' % (tmp_path, tmp_path))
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
