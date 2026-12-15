# SPDX-License-Identifier: Apache-2.0
"""THE EXPECTED ANSWER of a verify lane (2026-12-14; docs/plans/VERIFY_THROUGH_THE_PUBLIC_FUNCTIONS.md "Expected
values in the same fit"): tools/ops/gen_verify_table.py writes a function lane's conformance case `expect` list as the
lane's expectation entries (`expectation_lines`, read by core/verify_run.mojo `_answer_check` by the C runner's rule),
the old analytic oracle as one leading entry (`oracle_lines`), packs them into the lane's row (read back by the Python
mirror of the decoder), lists each lane's answer in core/verify_expectations.tsv (`lane_expectations`,
`expectations_tsv_text`) and classifies where an expectation comes from (`expectation_origin`). Pure functions of their
inputs; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_expectations.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _table():
    spec = importlib.util.spec_from_file_location("gen_verify_table", OPS / "gen_verify_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = _table()

#: capi/tests/function_conformance_metrics.json's first r2_score case (scikit-learn's docstring value)
R2_EXPECT = [{"name": "score", "values": [0.9486081370449679], "tolerance": 1e-6}]


def test_a_values_expectation_is_one_entry_of_every_list():
    lines = T.expectation_lines(R2_EXPECT, "metrics.r2_score")
    assert lines == ['    lane.expect_names.append(String("score"))',
                     "    lane.expect_forms.append(%d)" % T.EXPECT_VALUES,
                     "    lane.expect_counts.append(1)",
                     "    lane.expect_values.append(Float64(0.9486081370449679))",
                     "    lane.expect_tolerances.append(Float64(1e-06))",
                     '    lane.expect_texts.append(String(""))',
                     "    lane.expect_dtypes.append(-1)",
                     "    lane.expect_ranks.append(-1)"]


def test_text_contains_dtype_and_shape_follow_the_c_runner():
    # a text (or a contained text) is judged instead of values, as capi/tests/function_smoke.c `replay_case` does; a
    # dtype and a shape are judged beside them; a NaN value keeps its word
    lines = T.expectation_lines([
        {"name": "name", "text": "ridge", "values": [1.0], "dtype": "TEXT"},
        {"name": "report", "contains": "line"},
        {"name": "y", "values": [1.0, "nan"], "tolerance": 0, "dtype": "F32", "shape": [2, 1]},
        {"name": "t", "values": [5.0], "dtype": "DATETIME_NS"}], "f")
    forms = [int(x.rsplit("(", 1)[1].rstrip(")")) for x in lines if x.startswith("    lane.expect_forms.append(")]
    assert forms == [T.EXPECT_TEXT | T.EXPECT_DTYPE, T.EXPECT_CONTAINS, T.EXPECT_VALUES | T.EXPECT_DTYPE
                     | T.EXPECT_SHAPE, T.EXPECT_VALUES | T.EXPECT_DTYPE]
    counts = [x for x in lines if x.startswith("    lane.expect_counts.append(")]
    assert counts == ["    lane.expect_counts.append(0)", "    lane.expect_counts.append(0)",
                      "    lane.expect_counts.append(2)", "    lane.expect_counts.append(1)"]
    assert '    lane.expect_texts.append(String("ridge"))' in lines
    assert '    lane.expect_texts.append(String("line"))' in lines
    assert "    lane.expect_dtypes.append(%d)" % T.DTYPE_CODES["TEXT"] in lines
    assert "    lane.expect_dtypes.append(15)" in lines  # MOJOLEARN_DTYPE_DATETIME_NS
    assert "    lane.expect_ranks.append(2)" in lines
    assert lines.count("    lane.expect_extents.append(2)") == 1 and "    lane.expect_extents.append(1)" in lines
    assert any(x.startswith("    lane.expect_values.append(Float64(_bits64(UInt64(") for x in lines)  # the NaN


def test_a_malformed_expectation_refuses_the_table():
    with pytest.raises(T.TableError, match="no MOJOLEARN_DTYPE_ name"):
        T.expectation_lines([{"name": "x", "values": [1.0], "dtype": "Q99"}], "f")
    with pytest.raises(T.TableError, match="an expectation is"):
        T.expectation_lines([{"values": [1.0]}], "f")


def test_the_oracle_is_one_leading_entry():
    lines = T.oracle_lines([2.0, 0.5], 0.0)
    assert lines[:3] == ['    lane.expect_names.append(String(""))',
                         "    lane.expect_forms.append(%d)" % T.EXPECT_LEADING, "    lane.expect_counts.append(2)"]
    assert "    lane.expect_values.append(Float64(0.5))" in lines
    assert "    lane.expect_tolerances.append(Float64(0.0))" in lines


def _lane(lines, kind=1, src=None):
    return {"name": "metrics.r2_score", "kind": kind, "gpu_only": False, "fixture": 0, "fit_form": 0,
            "before_fit": False, "lines": lines, "src": src or {}}


def test_the_expectations_pack_and_read_back_in_order():
    packing = T.LanePacking()
    pool = packing.pr.Pool()
    lines = T.expectation_lines(R2_EXPECT + [{"name": "s", "text": "ok"}], "metrics.r2_score")
    row = packing.row(_lane(lines), pool)
    _struct, _head, ops = packing.unpacked(row, pool.packed())
    got = [(key, value) for key, value in ops if key.startswith("expect_")]
    assert got == [("expect_names", "score"), ("expect_forms", T.EXPECT_VALUES), ("expect_counts", 1),
                   ("expect_values", 0.9486081370449679), ("expect_tolerances", 1e-6), ("expect_texts", ""),
                   ("expect_dtypes", -1), ("expect_ranks", -1),
                   ("expect_names", "s"), ("expect_forms", T.EXPECT_TEXT), ("expect_counts", 0),
                   ("expect_tolerances", 0.0), ("expect_texts", "ok"), ("expect_dtypes", -1), ("expect_ranks", -1)]


def test_where_an_expectation_comes_from():
    assert T.expectation_origin("scikit-learn r2_score docstring data (sklearn/metrics/_regression.py)") == "independent"
    assert T.expectation_origin("the definition evaluated by hand on exact (dyadic) inputs") == "independent"
    assert T.expectation_origin("the value recorded from the CPU column's run") == "recorded"
    # recorded wins over an outside name in the same words: never relabelled independent
    assert T.expectation_origin("scikit-learn's call, its value recorded from our output") == "recorded"
    assert T.expectation_origin("core/metrics_reg_run.mojo:689") == "unstated"
    assert T.expectation_origin("") == "unstated"


def test_the_listing_names_every_lane_and_counts_the_digest_only_ones():
    values = _lane(T.expectation_lines(R2_EXPECT, "metrics.r2_score"),
                   src={"source": "scikit-learn r2_score docstring data"})
    refusal = dict(_lane(['    lane.expect_refusal = String("ValueError: no")']), name="identity.x-refused")
    oracle = dict(_lane(T.oracle_lines([0.5], 0.0), kind=0), name="distributed.analytic_sgd")
    none = dict(_lane([]), name="digest.only")
    assert T.lane_expectations(values) == (["values"], 1, "independent", "scikit-learn r2_score docstring data")
    assert T.lane_expectations(refusal)[:3] == (["refusal"], 1, "own-words")
    assert T.lane_expectations(oracle)[:3] == (["values"], 1, "independent")
    assert T.lane_expectations(none) == ([], 0, "-", "")
    text = T.expectations_tsv_text([values, refusal, oracle, none])
    assert "# lanes 4: with an expectation 3 (values 2, structure 0, refusal 1), none 1." in text
    assert "independent 2" in text and "own-words 1" in text
    assert "\ndigest.only\tfunction\tnone\t0\t-\t\n" in text
