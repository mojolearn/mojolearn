# SPDX-License-Identifier: Apache-2.0
"""The package's public import tables equal the data they are generated from (audit parity-tests E, chunk 1,
2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/test_import_formats_tables.py).

src/core/schema/imports/*.json is the one list of what Mojolearn imports. The core's table
(core/import_formats_table.mojo) is held to it by tools/ops/gen_import_formats.py --check
(tools/tests/test_gen_import_formats.py) and checks/native_tests/import_formats_drift.mojo; this file holds the
PUBLIC PYTHON names to it: `importers.supported_ops()`, `models.FAMILIES`, `models.config.*`,
`models.safetensors.*`, `models.tokenizer.PATTERNS` and `models.tokenizer.pattern_name()` (through the native call
that serves it): the values, their types and their order. It reads the source tree's data files, so it runs from a
checkout (skipped, saying so, away from the source tree). The old package's private layer tables and byte-LM row
(models/config.py `_LLAMA_LAYER`, `_BYTE_LM_*`) are the core's now (core/import_formats_table.mojo
`import_hf_layer_*`, `IMPORT_BYTE_LM_*`), held by the generator's check.

PARALLEL PLAN: every test is independent and reads its own file; pytest -n <cores> spreads them.
"""
import json
from pathlib import Path

import pytest

import mojolearn_capi as ml

DATA = Path(__file__).resolve().parents[2] / "src" / "core" / "schema" / "imports"


def _data(kind):
    if not DATA.is_dir():
        pytest.skip("src/core/schema/imports is not beside these tests (a test of the source tree)")
    return json.loads((DATA / (kind + ".json")).read_text())


def _same(got, want):
    """Equal values of equal types, in the same order (a dict compares its items in order)."""
    if isinstance(want, dict):
        assert list(got.items()) == list(want.items())
        assert [type(v) for v in got.values()] == [type(v) for v in want.values()]
    else:
        assert got == want
        assert [type(v) for v in got] == [type(v) for v in want]


def test_supported_ops_is_the_listed_rows():
    rows = [(r["op"], r["subset"]) for r in _data("onnx_ops")["ops"] if r.get("listed", True)]
    assert [tuple(r) for r in ml.importers.supported_ops()] == rows


def test_the_option_matrix_is_the_data():
    d = _data("hf_architectures")
    config = ml.models.config
    assert config.POSITION_CEILING == d["position_ceiling"] and type(config.POSITION_CEILING) is int
    _same(config.INTERFACE_DEFAULTS, d["interface_defaults"])
    _same(config.FIXED_TODAY, d["fixed_today"])
    assert [(mt, row[0], row[1]) for mt, row in ml.models.FAMILIES.items()] == [
        (r["model_type"], r["tokenizer"], r["note"]) for r in d["families"]]


def test_the_safetensors_tables_are_the_data():
    s = _data("weight_formats")["safetensors"]
    st = ml.models.safetensors
    assert [(k, tuple(v)) for k, v in st.DTYPES.items()] == [
        (r["dtype"], (r["typestr"], r["view"], r["itemsize"])) for r in s["dtypes"]]
    assert st.INDEX_NAME == s["index_name"] and st.SINGLE_NAME == s["single_name"]


def test_the_tokenizer_patterns_are_the_data():
    rows = _data("tokenizers")["patterns"]
    tok = ml.models.tokenizer
    assert [(k, tuple(v)) for k, v in tok.PATTERNS.items()] == [(r["name"], tuple(r["spellings"])) for r in rows]
    for r in rows:
        for spelling in r["spellings"]:
            assert tok.pattern_name(spelling) == r["name"]
    assert tok.pattern_name("not a known spelling") is None
