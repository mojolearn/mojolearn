# SPDX-License-Identifier: Apache-2.0
"""Lane w649 (item 2): the generator's "lead_of" output form (numpy's matmul stacks) and the core fields it writes,
checked in the generator, the schema row and core/function_call.mojo (no library needed)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _gen():
    spec = importlib.util.spec_from_file_location("gen_function_schema", OPS / "gen_function_schema.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lead_of_is_an_output_key():
    assert "lead_of" in _gen().OUTPUT_KEYS


def test_matmul_product_broadcasts_its_inputs_leading_axes():
    rows = json.loads((ROOT / "src" / "core" / "schema" / "functions" / "linalg.json").read_text())
    matmul = next(f for f in rows["functions"] if f["name"] == "matmul")
    product = next(o for o in matmul["outputs"] if o["name"] == "product")
    assert product["lead_of"] == ["a", "b"] and product["shape"] == "[m,n]" and "pack" in product
    arrays = {a["name"]: a for a in matmul["arrays"]}
    assert all(arrays[n]["any_rank"] is True for n in ("a", "b"))


def test_core_reads_the_form():
    call = (ROOT / "src" / "core" / "function_call.mojo").read_text()
    for word in ("var lead_a: Int", "var lead_b: Int", "var lead_axes: Bool", "def function_output_lead(",
                 "operands could not be broadcast together with remapped shapes"):
        assert word in call
    sizes = (ROOT / "src" / "core" / "function_route.mojo").read_text()
    assert "function_output_lead(plan[], i, view_of, arrays)" in sizes
    entry = (ROOT / "src" / "gemm" / "linalg_fn_entry.mojo").read_text()
    assert "def _matmul_stack(" in entry
