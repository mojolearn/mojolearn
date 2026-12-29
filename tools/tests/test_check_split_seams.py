# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_split_seams.py: a small split tree whose every (seam, unit) cell is answered passes; each way a cell
goes empty or wrong fails in words (lane split-wiring, 2026-12-09: the first split smoke's 'seam 62 is not in the prob
unit' and 'the stats unit has no seam 60')."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_split_seams as seams  # noqa: E402


def put(root, rel, text):
    # a source module is import-root-relative and lives under src/ (2026-12-09); the unit map stays at tools/ops/
    path = root / rel if rel.startswith("tools/") else root / "src" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


SPLIT_FORM = '''from core.split_unit import split_unit_seam
from core.split_unit_map import split_unit_of_family, SPLIT_UNIT_BETA
from core.seam_family_map import seam_admit_module, ADMIT_AT_X, ADMIT_AT_Y
from core.seam_ids_b import SEAM_A, SEAM_B


def seam_admit_shape(family: Int, x: Int) raises -> Bool:
    var at = seam_admit_module(family)
    if not (GATE):
        return False
    var unit = split_unit_of_family(family)
    var addresses: List[Int] = [x]
    var ints: List[Int] = [family]
    _ = split_unit_seam(unit, SEAM_B, addresses, ints^)
    return True


def seam_fixed() raises:
    var addresses = List[Int]()
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_BETA, SEAM_A, addresses, ints^)


def _finish(family: Int, seam: Int, mut words: List[Float64]) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=words))]
    var ints = List[Int]()
    _ = split_unit_seam(split_unit_of_family(family), seam, addresses, ints^)


def seam_one_finish(mut words: List[Float64]) raises:
    _finish(MEMBER_FAMILY_ONE, SEAM_A, words)
'''

SINGLE_FORM = '''from core.seam_family_map import seam_admit_module, ADMIT_AT_X, ADMIT_AT_Y
from fa.admit_alpha import alpha_shape
from fb.admit_beta import beta_shape


@always_inline
def seam_admit_shape(family: Int, x: Int) raises -> Bool:
    var unit = seam_admit_module(family)
    if unit == ADMIT_AT_X:
        return alpha_shape(family, x)
    if unit == ADMIT_AT_Y:
        return beta_shape(family, x)
    return False
'''


def answer_module(fn_shape, answer, seams_answered):
    lines = ["from core.seam_ids_b import SEAM_A, SEAM_B", "", "",
             "def %s(family: Int, x: Int) raises -> Bool:" % fn_shape, "    return True", "", "",
             "def %s(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:" % answer]
    for s in seams_answered:
        lines += ["    if seam == %s:" % s, "        return True"]
    lines.append("    return False")
    return "\n".join(lines) + "\n"


def root_text(unit, imports, direct=(), hook=False):
    lines = ["from core.split_unit import split_int, SEAM_SCHEMA_HOOK"]
    lines += ["from %s import %s" % (module, fn) for module, fn in imports]
    lines += ["", "", "def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:", "    var seam = split_int(pp, np, 0)"]
    if hook:
        lines += ["    if seam == SEAM_SCHEMA_HOOK:", "        split_hooks_answer(aa, na, pp, np)", "        return"]
    for s in direct:
        lines += ["    if seam == %s:" % s, "        return"]
    for _module, fn in imports:
        lines += ["    if %s(seam, aa, na, pp, np):" % fn, "        return"]
    lines.append('    raise Error("the %s unit has no seam " + String(seam))' % unit)
    return "\n".join(lines) + "\n"


def tree(root, gate="at == ADMIT_AT_X or at == ADMIT_AT_Y", beta_answers=("SEAM_B",), alpha_answers=("SEAM_B", "SEAM_A"),
         beta_direct=("SEAM_A",), beta_imports=None, hook=True, extra_ids=""):
    """Two units: alpha (family ONE = 1, module fa/admit_alpha.mojo) and beta (families TWO, THREE; module
    fb/admit_beta.mojo, hook_modules); one front overlay, its split form asking SEAM_B by family, SEAM_A of beta by
    name and SEAM_A of family ONE's unit through a helper's parameters."""
    put(root, "core/seam_ids_b.mojo", "comptime SEAM_A = 60\ncomptime SEAM_B = 62  # a note\n" + extra_ids)
    put(root, "core/split_unit.mojo", "comptime SEAM_SCHEMA_HOOK = 7\n")
    put(root, "core/member_families.mojo",
        "comptime MEMBER_FAMILY_ONE = 1\ncomptime MEMBER_FAMILY_TWO = 2\ncomptime MEMBER_FAMILY_THREE = 3\n"
        "comptime MEMBER_FAMILY_COUNT = 4\n")
    put(root, "core/seam_family_map.mojo",
        "from core.member_families import MEMBER_FAMILY_ONE, MEMBER_FAMILY_TWO, MEMBER_FAMILY_THREE\n\n"
        "comptime ADMIT_AT_NONE = 0\ncomptime ADMIT_AT_X = 1\ncomptime ADMIT_AT_Y = 2\n\n\n"
        "@always_inline\ndef seam_admit_module(family: Int) -> Int:\n"
        "    \"\"\"The map.\"\"\"\n"
        "    if family == MEMBER_FAMILY_ONE:\n        return ADMIT_AT_X\n"
        "    if (family == MEMBER_FAMILY_TWO\n            or family == MEMBER_FAMILY_THREE):\n        return ADMIT_AT_Y\n"
        "    return ADMIT_AT_NONE\n")
    put(root, "core/seam_admit.mojo", SINGLE_FORM)
    put(root, "capi/split/front/core/seam_admit.mojo", SPLIT_FORM.replace("GATE", gate))
    put(root, "fa/admit_alpha.mojo", answer_module("alpha_shape", "admit_alpha_answer", alpha_answers))
    put(root, "fb/admit_beta.mojo", answer_module("beta_shape", "admit_beta_answer", beta_answers))
    put(root, "capi/split/unit_alpha.mojo", root_text("alpha", [("fa.admit_alpha", "admit_alpha_answer")]))
    if beta_imports is None:
        beta_imports = [("fb.admit_beta", "admit_beta_answer")]
    put(root, "capi/split/unit_beta.mojo", root_text("beta", beta_imports, beta_direct, hook=hook))
    units = {
        "front": {"root": "capi/root.mojo",
                  "overlay": {"core/seam_admit.mojo": "capi/split/front/core/seam_admit.mojo"}, "function_rows": []},
        "units": [
            {"unit": "alpha", "root": "capi/split/unit_alpha.mojo", "member_rows": [], "function_rows": [],
             "families": [1], "kind_families": [], "words_families": []},
            {"unit": "beta", "root": "capi/split/unit_beta.mojo", "member_rows": [], "function_rows": [],
             "families": [2, 3], "kind_families": [], "words_families": [], "hook_modules": ["fb.hooks"]},
        ],
    }
    put(root, "tools/ops/capi_units.json", json.dumps(units, indent=1) + "\n")


def problems_of(root):
    problems, _cells = seams.check(root)
    return problems


def test_a_wired_tree_passes(tmp_path):
    tree(tmp_path)
    problems, cells = seams.check(tmp_path)
    assert problems == []
    got = {(c["seam"], c["unit"], c["via"]) for c in cells}
    assert ("SEAM_B", "alpha", "by family") in got and ("SEAM_B", "beta", "by family") in got
    assert ("SEAM_A", "beta", "fixed") in got
    assert ("SEAM_A", "alpha", "family ONE") in got  # through _finish's parameters
    assert ("SEAM_SCHEMA_HOOK", "beta", "hook_modules") in got


def test_a_unit_without_the_answer_is_an_empty_cell(tmp_path):
    # the first split smoke: the unit that holds the family has no answer for the seam the front asks it
    tree(tmp_path, beta_answers=())
    problems = problems_of(tmp_path)
    assert any(p.startswith("EMPTY CELL: SEAM_B (62) asked of unit beta") and "[2, 3]" in p for p in problems)


def test_an_answer_from_another_module_is_wrong_body(tmp_path):
    # beta answers SEAM_B with alpha's module: not the family code the single form calls for TWO / THREE
    tree(tmp_path, beta_imports=[("fa.admit_alpha", "admit_alpha_answer")])
    problems = problems_of(tmp_path)
    assert any(p.startswith("WRONG BODY: SEAM_B asked of unit beta") and "fb/admit_beta.mojo" in p for p in problems)


def test_a_gate_that_differs_from_the_single_form_fails(tmp_path):
    tree(tmp_path, gate="at == ADMIT_AT_X")
    problems = problems_of(tmp_path)
    assert any("lets ADMIT_AT_X through" in p and "dispatches ADMIT_AT_X, ADMIT_AT_Y" in p for p in problems)


def test_a_word_of_the_map_whose_families_two_units_hold_fails(tmp_path):
    # lane w1083: one module for families of two units is compiled by both
    tree(tmp_path)
    path = tmp_path / "src/core/seam_family_map.mojo"
    path.write_text(path.read_text().replace(
        "    if family == MEMBER_FAMILY_ONE:\n        return ADMIT_AT_X\n", "").replace(
        "    if (family == MEMBER_FAMILY_TWO\n", "    if (family == MEMBER_FAMILY_ONE or family == MEMBER_FAMILY_TWO\n"))
    found = [p for p in problems_of(tmp_path) if p.startswith("TWO UNITS: ")]
    assert found == ["TWO UNITS: ADMIT_AT_Y of core/seam_family_map.mojo names one module for families of alpha [1]; "
                     "beta [2, 3]: give each unit its own"]


def test_a_helper_parameter_is_resolved_from_its_callers(tmp_path):
    tree(tmp_path, alpha_answers=("SEAM_B",))
    problems = problems_of(tmp_path)
    assert any(p.startswith("EMPTY CELL: SEAM_A (60) asked of unit alpha") and "_finish" in p for p in problems)


def test_a_fixed_unit_and_the_hook_are_checked(tmp_path):
    tree(tmp_path, beta_direct=(), hook=False)
    problems = problems_of(tmp_path)
    assert any(p.startswith("EMPTY CELL: SEAM_A (60) asked of unit beta") for p in problems)
    assert any(p.startswith("EMPTY CELL: SEAM_SCHEMA_HOOK asked of unit beta") for p in problems)


def test_an_opt_in_unit_is_called_by_the_split_form_of_the_seam_it_names(tmp_path):
    # lane w955 (tools/ops/opt_in_units.py): the seam and its callee stay in the table, and the entry is held to them
    tree(tmp_path)
    path = tmp_path / "tools/ops/capi_units.json"
    m = json.loads(path.read_text())
    _problems, before = seams.check(tmp_path)
    beta = m["units"][1]

    def with_entry(seam):
        beta["opt_in"] = {"seam": seam, "param": "fmt", "value": "small"}
        path.write_text(json.dumps(m))
        return seams.check(tmp_path)
    problems, cells = with_entry("core/seam_admit.mojo")     # its split form asks SEAM_A of beta by name
    assert problems == [] and cells == before
    put(tmp_path, "core/seam_other.mojo", "def other():\n    pass\n")
    put(tmp_path, "capi/split/front/core/seam_other.mojo", "def other():\n    pass\n")
    m["front"]["overlay"]["core/seam_other.mojo"] = "capi/split/front/core/seam_other.mojo"
    problems, _cells = with_entry("core/seam_other.mojo")
    assert problems == ["OPT-IN: unit beta names the seam core/seam_other.mojo, whose split form "
                        "capi/split/front/core/seam_other.mojo never calls it"]
    problems, _cells = with_entry("core/seam_gone.mojo")
    assert len(problems) == 1 and "core/seam_gone.mojo, which is no key of front.overlay" in problems[0]


def test_two_names_of_one_id_fail(tmp_path):
    # both in use (beta compares SEAM_C): a unit answering one would answer a request for the other
    tree(tmp_path, extra_ids="comptime SEAM_C = 62\n", beta_direct=("SEAM_A", "SEAM_C"))
    assert any(p == "seam id 62 has two names: SEAM_B, SEAM_C" for p in problems_of(tmp_path))


def test_a_seam_named_count_that_is_no_seam_shares_an_id_freely(tmp_path):
    # core/seam_ids_meta.mojo SEAM_RSF_ENTRIES = 3 (a count) beside core/split_unit.mojo SEAM_SCVI_FILE_BYTES = 3
    tree(tmp_path, extra_ids="comptime SEAM_COUNT = 62\n")
    assert problems_of(tmp_path) == []


def test_a_docstring_that_quotes_a_compare_is_no_answer(tmp_path):
    tree(tmp_path, beta_answers=())
    path = tmp_path / "src/fb/admit_beta.mojo"
    path.write_text(path.read_text().replace(
        "def admit_beta_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:\n",
        "def admit_beta_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:\n"
        '    """Answers `seam == SEAM_B` one day."""\n'))
    problems = problems_of(tmp_path)
    assert any(p.startswith("EMPTY CELL: SEAM_B (62) asked of unit beta") for p in problems)


def test_an_answer_handed_on_to_another_module_is_followed(tmp_path):
    # beta's answer module answers nothing itself and hands the seam to fc/admit_more.mojo's answer
    tree(tmp_path, beta_answers=())
    put(tmp_path, "fc/admit_more.mojo", answer_module("more_shape", "admit_more_answer", ("SEAM_B",)))
    path = tmp_path / "src/fb/admit_beta.mojo"
    text = "from fc.admit_more import admit_more_answer\n" + path.read_text()
    path.write_text(text.replace("    return False\n", "    return admit_more_answer(seam, aa, na, pp, np)\n"))
    problems = problems_of(tmp_path)
    assert not any(p.startswith("EMPTY CELL: SEAM_B (62) asked of unit beta") for p in problems)
    # the single form calls fb/admit_beta.mojo for TWO / THREE: the answer is reached through it, so no WRONG BODY
    assert not any(p.startswith("WRONG BODY: SEAM_B asked of unit beta") for p in problems)


def test_a_seam_call_it_cannot_read_is_a_problem(tmp_path):
    tree(tmp_path)
    path = tmp_path / "src/capi/split/front/core/seam_admit.mojo"
    path.write_text(path.read_text() + "\n\ndef seam_odd() raises:\n    _ = split_unit_seam(SPLIT_UNIT_BETA)\n")
    assert any("cannot be read" in p and "seam_odd" in p for p in problems_of(tmp_path))


def test_a_gate_whose_single_form_is_missing_is_a_problem(tmp_path):
    tree(tmp_path)
    (tmp_path / "src/core/seam_admit.mojo").write_text("# no dispatch here\n")
    assert any("has no function seam_admit_shape" in p for p in problems_of(tmp_path))


def test_the_table_marks_an_empty_cell(tmp_path):
    tree(tmp_path, beta_answers=())
    _problems, cells = seams.check(tmp_path)
    ids, _ = seams.seam_ids(tmp_path)
    text = seams.table_text(cells, ids)
    assert "| 62 | SEAM_B | beta | by family | 2, 3 | **EMPTY** |" in text


def test_the_units_are_read_across_workers_with_the_same_answer(tmp_path, monkeypatch):
    # the parallel path (module note, PARALLEL PLAN) gives what the serial path gives
    tree(tmp_path, beta_answers=())
    serial = problems_of(tmp_path)
    monkeypatch.setattr(seams, "SERIAL_BELOW", 1)
    assert problems_of(tmp_path) == serial
