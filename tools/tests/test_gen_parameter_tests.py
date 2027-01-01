# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_parameter_tests.py on planted functions: the value a parameter that changes no answer gets, the array an answer is written
into, the mask over it, what gives no test and why, and the arms' rows.

    python3 -m pytest -q tools/tests/test_gen_parameter_tests.py
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import gen_parameter_tests as T  # noqa: E402

X = {"key": "x", "dtype": "F64", "rows": 3, "cols": 0, "data": [0.0, 1.0, 2.0]}
ANSWER = {"name": "result", "values": [1.0, 9, "nan"], "tolerance": 1e-9}
BASE = ("special.f", "by hand: 1, 9, none", [], [X], [ANSWER])
ROW = {"arrays": [{"name": "x"}, {"name": "out", "inplace": True, "dtypes": ["F32", "F64", "C128"]}, {"name": "where"}],
       "outputs": [{"name": "result", "kind": "data"}]}


def spec(kind, default=None):
    return {"kind": kind, "default": default}


def test_another_value_than_the_default():
    assert T.other_value(spec("boolean", False), ["bool"]) == {"kind": "bool", "integer": 1}
    assert T.other_value(spec("number", True), ["bool", "int"]) == {"kind": "bool", "integer": 0}
    assert T.other_value(spec("number"), ["int", "None"]) == {"kind": "int", "integer": 2}
    assert T.other_value(spec("number", 2), ["int"]) == {"kind": "int", "integer": 1}
    with pytest.raises(T.Untested):
        T.other_value(spec("word", "a"), ["str"])


def test_the_same_answer():
    wanted = {"workers": spec("number"), "axis": spec("number", -1)}
    (test, base, masked), = T.tests_of("special.f", wanted, ROW, {"workers": ["int", "None"], "axis": ["int"]}, [BASE])[0]
    assert test["lane"] == "identity.parameters.special.f.same" and test["expect"] == [ANSWER] and test["arrays"] == [X]
    assert test["values"] == [{"key": "workers", "kind": "int", "integer": 2}] and "by hand" in test["expect_source"]
    assert base is BASE and masked is None


def test_an_answer_written_where_a_mask_holds():
    (test, _, masked), = T.tests_of("special.f", {"out": spec("array"), "where": spec("array")}, ROW, {}, [BASE])[0]
    assert masked and test["written"] == ["out"]
    out, where = test["arrays"][1:]
    assert out == {"key": "out", "dtype": "F64", "shape": [3], "data": [9, 10, 9]}
    assert where == {"key": "where", "dtype": "BOOL", "shape": [3], "data": [1, 0, 1]}
    assert test["expect"] == [{"name": "out", "values": [1.0, 10, "nan"], "tolerance": 1e-9}]


def test_one_complex_number_against_a_mask_of_two():
    one = ("special.f", "by hand", [], [dict(X, rows=1, data=[0.0])], [{"name": "result", "values": [1.0, 2.0], "dtype": "C128"}])
    test = T.out_lane("special.f", ROW, [one])[0]
    assert test["arrays"][1]["shape"] == [2] and test["expect"][0]["values"] == [1.0, 2.0, 9, 9]


TRANSFORM = {"arrays": [{"name": "x"}, {"name": "out"}], "params": [{"name": "n"}, {"name": "axis"}, {"name": "norm"}, {"name": "pairs"}]}


def transform(path, dtype, data, answer, values=()):
    row = dict(TRANSFORM, outputs=[{"name": "result", "kind": "data", "dtype": dtype}])
    x = {"key": "x", "dtype": "F32", "rows": len(data), "cols": 0, "data": data}
    base = (path, "by hand", list(values), [x], [{"name": "result", "values": answer, "tolerance": 1e-6}])
    made, left = T.tests_of(path, {"axis": spec("number", -1), "pairs": spec("boolean", False)}, row, {}, [base])
    assert not left
    return [test for test, _, _ in made]


def test_a_line_laid_out_otherwise():
    line, pairs = transform("fft.fft", "C64", [1.0, 3.0], [4.0, 0.0, -2.0, 0.0])
    assert line["arrays"] == [{"key": "x", "dtype": "F32", "shape": [3, 1], "data": [1.0, 3.0, 7.0]}]
    assert [(v["key"], v.get("integer", v.get("text"))) for v in line["values"]] == [("n", 2), ("axis", 0), ("norm", "forward")]
    assert line["expect"][0]["values"] == [2.0, 0.0, -1.0, 0.0] and line["expect"][0]["shape"] == [2, 1]
    assert pairs["arrays"][0] == {"key": "x", "dtype": "F32", "shape": [2, 2], "data": [1.0, 0.0, 3.0, 0.0]}
    assert pairs["expect"][0]["dtype"] == "F32" and pairs["expect"][0]["shape"] == [2, 2]


def test_half_a_spectrum_and_an_inverse():
    line, pairs = transform("fft.hfft", "F32", [1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])
    assert line["values"][0]["integer"] == 4 and line["expect"][0]["values"] == [0.25] * 4 and pairs["expect"][0]["shape"] == [4]
    assert T.scale_of("fft.ihfft", [4], 2) == 4.0 and T.scale_of("fft.dct", [4], 1) == 1 / 6 and T.scale_of("fft.idstn", [2, 2], 1) == 36.0
    assert T.scale_of("fft.dst", [3], 2) == 1 / 6
    assert T.transform_of("signal.f", TRANSFORM) is None and T.transform_of("fft.fftshift", {"arrays": [{"name": "x"}]}) is None


def test_without_a_test():
    given = (BASE[0], BASE[1], [{"key": "workers", "kind": "int", "integer": 1}], BASE[3], BASE[4])
    assert T.tests_of("special.f", {"workers": spec("number")}, ROW, {"workers": ["int"]}, [given]) == (
        [], [("workers", "no case with a stated answer leaves it out")])
    short = (BASE[0], BASE[1], [], [X], [dict(ANSWER, values=[1.0])])
    with pytest.raises(T.Untested, match="shape"):
        T.out_lane("special.f", ROW, [short])
    with pytest.raises(T.Untested, match="written in place"):
        T.out_lane("special.f", {"arrays": [{"name": "x"}]}, [BASE])


def test_broadcast():
    assert T.broadcast([[2, 1], [3], []]) == [2, 3] and T.broadcast([[2], [3]]) is None


def test_an_answer_of_this_library_s_own_gives_no_test():
    G = T.MC._generator()
    assert T.stated(G, BASE[1], [ANSWER])
    assert not T.stated(G, "", [ANSWER]) and not T.stated(G, "the recorded output of the first run", [ANSWER])
    assert not T.stated(G, BASE[1], [dict(ANSWER, relation="within")]) and not T.stated(G, BASE[1], [{"name": "result", "shape": [3]}])
    case = {"source": BASE[1], "values": [], "arrays": [X], "expect": [ANSWER]}
    units = [("X", {"function": "special.f", "cases": [dict(case, source="our own output"), dict(case, refusal="no"), case]}),
             ("V", {"name": "identity.g", "function": "special.g", "expect_source": "golden", "expect": [ANSWER]})]
    assert T.bases(G, None, units) == {"special.f": [BASE]}


def test_a_test_without_an_arm_is_named():
    about = {"identity.parameters.special.f.same": ("special.f", None), "identity.parameters.special.g.same": ("special.g", None)}
    table = "a1\tp.patch\tcapi\tcpu+gpu\tcore:special.f\tsaid\n"
    assert T.without_arm(about, table) == ["identity.parameters.special.g.same"]


def test_the_arms():
    table = "\n".join(["#", "a1\tp.patch\tcapi\tcpu+gpu\tcore:special.f,core:other\tsaid", T.MARKS[0],
                       "mine\tq.patch\tcapi\tcpu\tcore:special.g\tsaid", T.MARKS[1], ""])
    rows = T.arm_rows({"identity.parameters.special.f.same": ("special.f", None), "identity.parameters.special.g.same": ("special.g", None),
                       "identity.parameters.special.f.out": ("special.f", True)}, table)
    assert [r.split("\t")[:2] for r in rows] == [["parameters-a1", "p.patch"], ["parameters-where-dropped", T.MASK_PATCH[1]]]
    assert all(r.count("\t") == 5 for r in rows) and "special.g" not in "".join(rows)
