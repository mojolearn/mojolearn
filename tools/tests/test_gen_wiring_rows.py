# SPDX-License-Identifier: Apache-2.0
"""Lane wiring-rows (2026-12-08): the forms this lane taught the generators and the core, checked in what the
generators and templates write and in the schema files (no library needed). One test per closed parity row, named
by its row (its verify key: `test_<group>_<row>_...`).

    python3 -m pytest -q tools/tests/test_gen_wiring_rows.py
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

_spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

NONE5 = ["", "", "", "", ""]


def _schema(name):
    return json.loads((ROOT / "core" / "schema" / name).read_text())


def _estimator(doc, name):
    for e in doc["estimators"]:
        if e["name"] == name:
            return e
    raise KeyError(name)


def _param(e, name):
    for p in e["params"]:
        if p["name"] == name:
            return p
    raise KeyError(name)


def _problems_of(e, p, j=0):
    del gen._PROBLEMS[:]
    gen.check_param(e, p, j, "T " + p["name"], {"method": None, "params": e["params"], "pending": False})
    return list(gen._PROBLEMS)


def _emitted(e, j=0):
    lines = []
    gen.mojo_param(lines, e["params"][j], "p%d" % j, e, j, gen.Texts(), "e.params", [])
    return "\n".join(lines)


def _int_list(**kw):
    p = {"name": "order", "type": "int_list", "default": [1, 0, 0], "length": 3, "length_text": "ValueError: len",
         "element_text": "ValueError: whole", "pack": {"words": 1}, "stage": "construct", "value": "tuple",
         "doc": "A.", "kind_texts": NONE5 + [""]}
    p.update(kw)
    return p


def _est(params):
    return {"name": "T", "kind": 0, "role": "transformer", "words": 8, "doc": "T.", "python": "x.py",
            "signature": [p["name"] for p in params], "params": params, "methods": [], "attributes": [], "_conds": []}


# ---- G02 W2: a list element that is no number


def test_g02_w2_element_type_text_is_emitted_and_checked():
    p = _int_list(element_type_text="TypeError: ARIMA orders require native numeric scalars")
    e = _est([p])
    assert not _problems_of(e, p)
    assert ".element_type_text = " in _emitted(e)
    bad = _int_list(type="number", element_type_text="TypeError: x")
    assert any("element_type_text goes with" in t for t in _problems_of(_est([bad]), bad))


def test_g02_w2_arima_orders_carry_the_old_type_text():
    arima = _estimator(_schema("forecast.json"), "ARIMA")
    for name in ("order", "seasonal_order"):
        assert _param(arima, name)["element_type_text"] == "TypeError: ARIMA orders require native numeric scalars"
    reader = (ROOT / "core" / "member_schema.mojo").read_text()
    assert "def _tree_elements(" in reader and "p.element_type_text.byte_length() > 0" in reader


# ---- G05 W5: a dtype_from_block U8 block is numbers; text is marked TEXT by its member


def test_g05_w5_u8_block_is_text_only_when_marked():
    run = (ROOT / "core" / "member_schema_run.mojo").read_text()
    assert "(view.dtype == SCHEMA_DTYPE_TEXT and a.dtype_from_block)" in run
    assert "view.dtype == MEMBER_U8 and a.source == SCHEMA_ATTR_BLOCK and (a.dtype == SCHEMA_DTYPE_TEXT or a.dtype_from_block)" not in run
    mm = (ROOT / "mixedmodels" / "mixedmodels_member.mojo").read_text()
    assert "return _Groups(codes^, k, block^, _MM_DTYPE_TEXT, len(text))" in mm
