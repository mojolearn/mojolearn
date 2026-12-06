# SPDX-License-Identifier: Apache-2.0
"""The Python package's public import tables equal the data they are generated from (lane FORMATS, 2026-12-06):
core/schema/imports/*.json is the one list of what Mojolearn imports; tools/ops/gen_import_formats.py generates
mojolearn._import_formats from it, and mojolearn.importers / mojolearn.models expose those rows under their public
names. This is a Python boundary test (AGENTS.md "Testing is in Mojo": the thing tested is the public Python
surface): the values, their types and their order, read through the public names, and `supported_ops()` and
`pattern_name()` through the native calls that serve them. It reads the source tree's data files, so it runs from a
checkout (it is skipped, saying so, when the package is tested away from its source tree)."""
import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[3] / "core" / "schema" / "imports"


def _data(kind):
    if not DATA.is_dir():
        pytest.skip("core/schema/imports is not beside this package (a test of the source tree)")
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
    from mojolearn import importers
    rows = [(r["op"], r["subset"]) for r in _data("onnx_ops")["ops"] if r.get("listed", True)]
    assert importers.supported_ops() == rows


def test_the_option_matrix_is_the_data():
    from mojolearn.models import config
    d = _data("hf_architectures")
    assert config.POSITION_CEILING == d["position_ceiling"] and type(config.POSITION_CEILING) is int
    _same(config.INTERFACE_DEFAULTS, d["interface_defaults"])
    _same(config.FIXED_TODAY, d["fixed_today"])
    assert [(mt, row[1], row[2]) for mt, row in config.FAMILIES.items()] == [
        (r["model_type"], r["tokenizer"], r["note"]) for r in d["families"]]
    tables = {"llama": config._LLAMA_LAYER, "qkv_bias": config._QKV_BIAS_LAYER, "qk_norm": config._QK_NORM_LAYER,
              "mamba1": config._MAMBA1_LAYER, "mamba2": config._MAMBA2_LAYER}
    assert list(tables) == list(d["layer_tables"])
    for name, rows in d["layer_tables"].items():
        assert tables[name] == [(key, ckpt, None) for key, ckpt in rows], name


def test_the_byte_lm_row_is_the_data():
    from mojolearn.models import config
    b = _data("own_formats")["byte_lm"]
    assert config._BYTE_LM_ROW[1:] == (b["tokenizer"], b["note"])
    _same(config._BYTE_LM_FIXED, b["fixed"])
    assert config._BYTE_LM_LAYER == [(key, ckpt, None) for key, ckpt in b["layer"]]


def test_the_safetensors_tables_are_the_data():
    from mojolearn.models import safetensors
    s = _data("weight_formats")["safetensors"]
    assert list(safetensors.DTYPES.items()) == [
        (r["dtype"], (r["typestr"], r["view"], r["itemsize"])) for r in s["dtypes"]]
    assert safetensors.INDEX_NAME == s["index_name"] and safetensors.SINGLE_NAME == s["single_name"]


def test_the_tokenizer_patterns_are_the_data():
    from mojolearn.models import tokenizer
    rows = _data("tokenizers")["patterns"]
    assert list(tokenizer.PATTERNS.items()) == [(r["name"], tuple(r["spellings"])) for r in rows]
    for r in rows:
        for spelling in r["spellings"]:
            assert tokenizer.pattern_name(spelling) == r["name"]
    assert tokenizer.pattern_name("not a known spelling") is None
