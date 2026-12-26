# SPDX-License-Identifier: Apache-2.0
"""An estimator lane's expect may state a non-finite answer (lane w601a, 2026-12-22): torch's NaN mean over no kept
target (identity.session-torch.ce-all-ignored) is a value verify must be able to judge. JSON has no NaN, so the lane
writes "nan" / "inf" / "-inf"; gen_member_schema.lane_expect_oracles keeps the word, gen_verify_table writes it as its
IEEE word, and core/verify_run.mojo `_leading_check` passes a NaN expectation only against a NaN answer. Pure functions
of their inputs; no build.

    python3 -m pytest -q tools/tests/test_gen_lane_expect_nonfinite.py
"""
import importlib.util
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load("gen_member_schema")
TABLE = _load("gen_verify_table")


def test_a_nan_and_the_infinities_are_accepted_as_words():
    got = GEN.lane_expect_oracles({"values": ["nan", "inf", "-inf", 1], "atol": 0.0})
    assert got == [{"values": ["nan", "inf", "-inf", 1.0], "atol": 0.0}]


def test_a_list_of_oracles_keeps_each_atol():
    got = GEN.lane_expect_oracles([{"values": [0.5], "atol": 1e-6}, {"values": ["nan"]}])
    assert got == [{"values": [0.5], "atol": 1e-6}, {"values": ["nan"], "atol": 0.0}]


def test_other_words_and_shapes_are_refused():
    for bad in ({"values": ["NaN"], "atol": 0}, {"values": [True], "atol": 0}, {"values": [], "atol": 0},
                {"values": [1.0], "atol": -1}, {"values": [1.0], "tolerance": 0}, [], "nan"):
        assert GEN.lane_expect_oracles(bad) is None, bad


def test_a_named_oracle_judges_its_output_by_name():
    # (lane w695) "name": the output the oracle states (a CSR result's data, which follows its indptr)
    got = GEN.lane_expect_oracles({"name": "data", "values": [1, 2.0], "atol": 0.0})
    assert got == [{"values": [1.0, 2.0], "atol": 0.0, "name": "data"}]
    for bad in ({"name": "", "values": [1.0]}, {"name": 3, "values": [1.0]}):
        assert GEN.lane_expect_oracles(bad) is None, bad
    lines = TABLE.oracle_lines([1.0], 0.0, "data")
    assert '    lane.expect_names.append(String("data"))' in lines
    assert "    lane.expect_forms.append(%d)" % TABLE.EXPECT_VALUES in lines


def test_a_named_oracle_may_state_its_extents_alone():
    # (lane w719) the split sizes of a splitter that draws its rows
    got = GEN.lane_expect_oracles([{"name": "0.0", "shape": [6]}, {"name": "0.1", "shape": [2]}])
    assert got == [{"name": "0.0", "shape": [6]}, {"name": "0.1", "shape": [2]}]
    for bad in ({"shape": [2]}, {"name": "0.1", "shape": 2}, {"name": "0.1", "shape": [-1]},
                {"name": "0.1", "shape": [2], "values": [1.0]}):
        assert GEN.lane_expect_oracles(bad) is None, bad
    lines = TABLE.oracle_lines([], 0.0, "0.1", None, [2])
    assert "    lane.expect_forms.append(%d)" % TABLE.EXPECT_SHAPE in lines
    assert "    lane.expect_ranks.append(1)" in lines and "    lane.expect_extents.append(2)" in lines


def test_a_named_oracle_states_a_text_fields_values():
    # the labels a predict answers, a newline after each
    got = GEN.lane_expect_oracles([{"name": "predict", "contains": "b\na\n"}, {"name": "predict", "shape": [1, 2]}])
    assert got == [{"name": "predict", "contains": "b\na\n"}, {"name": "predict", "shape": [1, 2]}]
    for bad in ({"contains": "b\n"}, {"name": "predict", "contains": ""}, {"name": "predict", "contains": 1},
                {"name": "predict", "contains": "b\n", "values": [1.0]}):
        assert GEN.lane_expect_oracles(bad) is None, bad
    lines = TABLE.oracle_lines([], 0.0, "predict", None, None, "b\na\n")
    assert "    lane.expect_forms.append(%d)" % TABLE.EXPECT_CONTAINS in lines


def test_a_named_oracle_may_be_one_columns():
    # (lane w930a) a Session's record of its transfers: one text on the Apple GPU library, another on every other one
    pair = [{"name": "report", "text": "0", "column": "not_metal"}, {"name": "report", "text": "1", "column": "metal"}]
    assert GEN.lane_expect_oracles(pair) == pair
    for bad in ({"text": "0", "column": "metal"}, {"values": [1.0], "column": "metal"},
                {"name": "report", "text": "0", "column": "any"}, {"name": "report", "text": "0", "column": "tpu"},
                {"name": "report", "column": "metal"}):
        assert GEN.lane_expect_oracles(bad) is None, bad
    assert sorted(GEN.EXPECT_COLUMN_WORDS + ("any",)) == sorted(TABLE.EXPECT_COLUMN_BITS)
    for column, name in (("cpu", "ON_CPU"), ("gpu", "ON_GPU"), ("metal", "ON_METAL"), ("not_metal", "OFF_METAL")):
        bit = TABLE.EXPECT_COLUMN_BITS[column]
        lines = TABLE.oracle_lines([], 0.0, "report", "0", None, None, None, column)
        assert "    lane.expect_forms.append(%d)" % (TABLE.EXPECT_TEXT | bit) in lines
        types = (ROOT / "src" / "core" / "verify_types.mojo").read_text()
        assert "comptime VERIFY_EXPECT_%s = %d\n" % (name, bit) in types
        assert "VERIFY_EXPECT_%s" % name in (ROOT / "src" / "core" / "verify_run.mojo").read_text()
    bits = list(TABLE.EXPECT_COLUMN_BITS.values())
    assert len(set(bits)) == len(bits) and all(b & (b - 1) == 0 for b in bits)


def test_the_table_writes_the_nan_as_its_ieee_word():
    lines = TABLE.oracle_lines(["nan"], 0.0)
    word = struct.unpack("<Q", struct.pack("<d", math.nan))[0]
    assert "    lane.expect_values.append(Float64(_bits64(UInt64(%d))))" % word in lines


def test_the_verify_judge_passes_a_nan_only_against_a_nan():
    text = (ROOT / "src" / "core" / "verify_run.mojo").read_text()
    assert "var nan_ok = isnan(want) and isnan(got)" in text
    assert "if not nan_ok and got != want and not (abs(got - want) <= tol):" in text
