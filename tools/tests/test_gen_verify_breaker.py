# SPDX-License-Identifier: Apache-2.0
"""audit w483a (2026-12-17; AGENTS.md "Verification has light fixtures"): the generated-array rule "breaker"
(tools/ops/gen_verify_table.py `generated_values`, tools/ops/gen_member_schema.py VERIFY_GEN_RULES) that keeps the
lane identity.x-decomp-eigh-wide-mincovdet.breaker light: the hash grid with its last column a copy of the first,
except row 0, which is zero but 0.5 in the last column. Lane w942: the rules "flat" (the singular lane) and "loading"
(the wide rotation lanes). Pure functions of their inputs; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_breaker.py
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_breaker_rule_copies_the_first_column_except_in_row_zero():
    table = _load("gen_verify_table")
    rows, cols = 12, 5
    v = table.generated_values("breaker", [rows, cols], None, "test")
    h = table.generated_values("hash", [rows, cols], None, "test")
    assert len(v) == rows * cols
    assert v[:cols] == [0.0] * (cols - 1) + [0.5]   # row 0, the breaker
    for i in range(1, rows):
        row = v[i * cols:(i + 1) * cols]
        assert row[:cols - 1] == h[i * cols:i * cols + cols - 1]   # the hash grid
        assert row[cols - 1] == row[0]                              # the exact null direction
    assert "breaker" in _load("gen_member_schema").VERIFY_GEN_RULES


def test_the_mincovdet_breaker_lane_uses_it_at_a_small_support():
    lanes = json.loads((ROOT / "src" / "core" / "schema" / "verify_lanes.d" / "G10.json").read_text())
    lanes = lanes if isinstance(lanes, list) else lanes.get("lanes", [])
    lane = next(x for x in lanes if x.get("lane") == "identity.x-decomp-eigh-wide-mincovdet.breaker")
    assert lane["construct"] == {"random_state": 0, "support_fraction": 0.1875}   # h = int(0.1875 * 384) = 72
    (array,) = lane["fit_output"]["arrays"]
    assert array["gen"] == "breaker" and array["shape"] == [384, 64]


def test_the_flat_rule_is_the_hash_grid_with_a_zero_last_column():
    table = _load("gen_verify_table")
    rows, cols = 9, 4
    v = table.generated_values("flat", [rows, cols], None, "test")
    h = table.generated_values("hash", [rows, cols], None, "test")
    for i in range(rows):
        assert v[i * cols:(i + 1) * cols] == h[i * cols:i * cols + cols - 1] + [0.0]


def test_the_loading_rule_is_near_diagonal_and_its_columns_have_mean_zero():
    table = _load("gen_verify_table")
    rows, cols = 128, 64
    v = table.generated_values("loading", [rows, cols], None, "test")
    assert len(v) == rows * cols
    half = cols * cols
    assert v[half:] == [-x for x in v[:half]]   # the second half is the first with its signs turned
    for i in range(cols):
        for j in range(cols):
            off = v[i * cols + j] - (16.0 + j / 4.0 if i == j else 0.0)
            assert abs(off) <= 0.125            # an eighth of a value in [-1, 1)
            assert off * 4096.0 == int(off * 4096.0)   # exact in float32


def test_the_wide_rotation_and_singular_lanes_use_them_at_the_wide_solve_floor():
    lanes = json.loads((ROOT / "src" / "core" / "schema" / "verify_lanes.d" / "G10.json").read_text())["lanes"]
    held = {x["lane"]: x for x in lanes if x["lane"].startswith("identity.x-decomp-eigh-wide-")}
    for which in ("varimax", "quartimax"):
        lane = held["identity.x-decomp-eigh-wide-rotation." + which]
        assert lane["construct"] == {"n_components": 64, "rotation": which, "max_iter": 1}
        (array,) = lane["fit_output"]["arrays"]
        assert array["gen"] == "loading" and array["shape"] == [128, 64]
    (array,) = held["identity.x-decomp-eigh-wide-mincovdet.singular"]["fit_output"]["arrays"]
    assert array["gen"] == "flat" and array["shape"] == [128, 64]
