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
        "fam/more.mojo": "def work[DEVICE: Bool](a: Int, b: Int):\n    pass\n\n\ndef held(mut a: Int):\n    pass\n",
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


def test_the_root_calls_every_chosen_function_on_words_of_its_own(tree):
    src, _m = tree
    text = MI.root_text(src, ["fam.function_rows_one:fn_one_route", "fam.member_route_rows_m:m_route",
                              "fam.more:work[True]"])
    assert "from fam.function_rows_one import fn_one_route\n" in text
    assert "        _ = fn_one_route(String(w[unsafe_offset=0]))\n" in text
    assert "        _ = m_route(w[unsafe_offset=1], w[unsafe_offset=2], w[unsafe_offset=3])\n" in text
    assert "        work[True](w[unsafe_offset=4], w[unsafe_offset=5])\n" in text  # (returns nothing)
    assert text.count("@export") == 1
    for call, words in (("fam.more:held", "neither Int nor String"), ("fam.more:gone", "no plain `def gone`"),
                        ("fam.lost:f", "no file"), ("fam/more:work", "--call takes")):
        with pytest.raises(ValueError, match=words):
            MI.root_text(src, [call])


def test_every_part_of_the_real_decomposition_unit_has_a_root():
    parts = MI.parts_of(MI.capi_split.load_map(), "decomposition")
    assert {"f3a", "f3b", "f7", "tridiag", "eig_general", "linalg_matrix", "sparse_direct", "interpolate", "fam2e",
            "pca_ops_unit"} <= set(parts)
    text = MI.root_text(MI.SRC, list(parts.values()))
    assert text.count("        _ = ") == len(parts)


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
    env = MI.compile_environment(given, tmp_path / "c.txt", False)
    assert env["MACOSX_DEPLOYMENT_TARGET"] == MI.macos_floor.METAL_MINIMUM_MACOS
    assert env["CC_PRINT_OPTIONS"] == "1" and env["CC_PRINT_OPTIONS_FILE"] == str(tmp_path / "c.txt")
    assert "MACOSX_DEPLOYMENT_TARGET" not in MI.compile_environment(given, tmp_path / "c.txt", True)
    assert given == {"PATH": "/bin", "MACOSX_DEPLOYMENT_TARGET": "11.0"}


def test_no_product_build_step_names_this_tool():
    assert "tools/ops/metal_isolate.py" not in MI.capi_split.KEY_BUILD
    for rel in ("tools/ops/capi_split.py", "tools/ops/capi_build.sh", "tools/compile_slot.sh", "tools/ops/unit_store.py",
                "tools/ops/apple_release_build.sh"):
        assert "metal_isolate" not in (MI.REPO / rel).read_text(), rel


@pytest.mark.parametrize("sdk_minimum", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_a_run_reports_the_last_command_the_macos_and_the_crash_reports(tree, tmp_path, monkeypatch, capsys, fails,
                                                                        sdk_minimum):
    src, m = tree
    out, db, seen = tmp_path / "out", tmp_path / "crashdb", {}
    (db / "completed").mkdir(parents=True)
    (db / "completed" / "old.dmp").write_text("")

    def staged(_m, dest):
        (dest / "capi" / "split").mkdir(parents=True)
        return [("front", "capi/front.mojo"), ("u", "capi/split/unit_u.mojo")]

    def compiled(where, _name, root, library, flags, _jobs, log, slot, _pixi):
        seen.update(root=root, slot=slot, flags=flags, macos=MI.os.environ.get("MACOSX_DEPLOYMENT_TARGET"),
                    text=(where / root).read_text())
        Path(MI.os.environ["CC_PRINT_OPTIONS_FILE"]).write_text("metal -cc1 k1\nair-lld k2.air\n")
        (where / "k2.air").write_text("")
        if fails:
            log.write_text("a/unit_u.mojo:1:1: error: Metal Compiler failed\n")
            (db / "completed" / "new.dmp").write_text("")
            return 1, 3, 1.0, {}
        text = b"air64-apple-macosx15.0.0"
        size = 88 + len(text)
        library.write_bytes(b"MTLB" + b"\0" * 12 + struct.pack("<Q", size) + b"\0" * 64 + text)
        return 0, 3, 1.0, {}

    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "11.0")
    for name in ("CC_PRINT_OPTIONS", "CC_PRINT_OPTIONS_FILE", "CCC_OVERRIDE_OPTIONS", "METAL_CCC_OVERRIDE_OPTIONS"):
        monkeypatch.setenv(name, "")  # (the run sets them; put back after the test)
    monkeypatch.setattr(MI, "CRASH_DB", db)
    monkeypatch.setattr(MI.capi_split, "load_map", lambda: m)
    monkeypatch.setattr(MI.capi_split, "stage", staged)
    monkeypatch.setattr(MI.capi_split, "target_flags", lambda target, mode: [target, mode])
    monkeypatch.setattr(MI.capi_split, "compile_one", compiled)
    monkeypatch.setattr(MI.subprocess, "run", lambda *a, **k: None)
    args = MI.argparse.Namespace(unit="u", mode="identical", out_dir=str(out), parts=["one"], without=[], call=[],
                                 sdk_minimum=sdk_minimum)
    assert MI.run(args, src) == (1 if fails else 0)
    assert seen["root"] == MI.DIAG_ROOT and "fn_one_route" in seen["text"] and "fn_two_route" not in seen["text"]
    assert seen["slot"] is False and seen["flags"] == ["metal", "identical"]
    assert seen["macos"] == (None if sdk_minimum else MI.macos_floor.METAL_MINIMUM_MACOS)
    doc = json.loads((out / "result.json").read_text())
    assert doc["metal_commands"] == 2 and doc["kept_files"] == 1 and doc["sdk_minimum"] is sdk_minimum
    said = capsys.readouterr().out
    if fails:
        assert doc["crash_reports"] == [str(db / "completed" / "new.dmp")]
        assert "air-lld k2.air" in said and "Metal Compiler failed" in said
    else:
        assert doc["metal_libraries"] == 1 and doc["macos"] == {"15.0.0": 1} and doc["crash_reports"] == []
