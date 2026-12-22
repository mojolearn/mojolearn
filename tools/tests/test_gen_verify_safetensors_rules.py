# SPDX-License-Identifier: Apache-2.0
"""THE SAFETENSORS WEIGHT RULES of a verify lane's generated checkpoint (tools/ops/gen_verify_table.py
`safetensors_bytes`, tools/ops/gen_member_schema.py VERIFY_SAFETENSORS_RULES; audit w692a, 2026-12-23): rule "zero" writes
every weight +0.0 (the judged causal-LM tests of core/schema/verify_lanes.d/judged_lmcausal.json), and a file of zeros
only has no tamper byte (a zero word plus one is a subnormal a flush-to-zero device reads as 0), so the lane's marked
call takes the tamper; rule "p3lm3" keeps its first nonzero weight as the tamper byte. Pure functions of their inputs;
no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_safetensors_rules.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = _load("gen_verify_table")

#: two tensors of the tiny llama's kinds: a rank-1 norm and a rank-2 projection
TENSORS = [["model.norm.weight", [2]], ["lm_head.weight", [3, 2]]]


def _parts(raw):
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n].decode("utf-8"))
    return n, header, raw[8 + n:]


def test_the_zero_rule_writes_zeros_and_no_tamper_byte():
    raw, at = T.safetensors_bytes({"tensors": TENSORS, "rule": "zero"})
    n, header, data = _parts(raw)
    assert header["model.norm.weight"] == {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
    assert header["lm_head.weight"] == {"dtype": "F32", "shape": [3, 2], "data_offsets": [8, 32]}
    assert struct.unpack("<8f", data) == (0.0,) * 8
    assert at == -1  # no nonzero weight: the lane's marked call takes the tamper


def test_the_p3lm3_rule_keeps_its_first_nonzero_weight_as_the_tamper_byte():
    raw, at = T.safetensors_bytes({"tensors": TENSORS, "rule": "p3lm3"})
    n, header, data = _parts(raw)
    values = struct.unpack("<8f", data)
    # rank 1: 1.0; tensor t = 1, element k: ((7 k + 3 t) mod 13 - 6) / 16 = -3/16, 4/16, -2/16, 5/16, -1/16, 6/16
    assert values == (1.0, 1.0, -0.1875, 0.25, -0.125, 0.3125, -0.0625, 0.375)
    assert at == 8 + n + 8  # the first word of lm_head.weight, the first rank-2 tensor


def test_the_rules_are_the_ones_the_schema_admits():
    schema = _load("gen_member_schema")
    assert schema.VERIFY_SAFETENSORS_RULES == ("p3lm3", "ramp", "zero")
    f = {"name": "d/model.safetensors", "safetensors": {"tensors": TENSORS, "rule": "zero"}, "tamper_at": -1}
    assert schema._verify_file_ok(f)
    assert not schema._verify_file_ok(dict(f, safetensors={"tensors": TENSORS, "rule": "ones"}))
