# SPDX-License-Identifier: Apache-2.0
"""mojolearn.importers at the Python boundary: what the ONNX reader's refusals and answers look like in Python.

Lane parity-tests (2026-12-09): the Python-boundary part of the old package's bindings/mojolearn/tests/
test_import_onnx.py (last at e8b04101e1^). The reader's correctness (every graph field, every refusal text, the shape
resolution, on every old case) is the native check src/checks/native_tests/onnx_reader.mojo over stored fixtures;
here only what Python adds: the refusal is the package's UnsupportedModel, a ValueError, whose `problems` is a tuple
of (name, op or None, reason) in graph order; a file that is not a model is a ValueError, a missing one a
FileNotFoundError; a read model's GraphIR answers its opset and source; supported_ops() is a list. The models are
written by the old tests' own protobuf writer (tools/oracle/onnx_fixture.py, a testing tool of the source tree: no
`onnx` package needed)."""
import sys
from pathlib import Path

import pytest

from _adapter_support import ml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "oracle"))
fx = pytest.importorskip("onnx_fixture")

importers = ml.importers


def test_a_read_model_answers_its_opset_and_source(tmp_path):
    f = fx.write_fixture("conv_relu_maxpool_flatten_gemm", tmp_path)
    g = importers.onnx.read(f.path)
    assert g.opset == 17 and g.source == f.path


def test_refuse_opset_12_by_version(tmp_path):
    path = fx.make_model(str(tmp_path / "old.onnx"), [fx.node("Relu", ["x"], ["y"], name="r")],
                         [("x", "f32", (2, 2))], [("y", "f32", (2, 2))], opset=12)
    with pytest.raises(importers.UnsupportedModel) as e:
        importers.onnx.read(path)
    assert isinstance(e.value, ValueError)
    assert "opset 12" in str(e.value) and "version_converter" in str(e.value)


def test_refuse_ml_domain_by_domain(tmp_path):
    nodes = [fx.node("Relu", ["x"], ["h"], name="r"),
             fx.node("LinearClassifier", ["h"], ["y"], name="clf", domain="ai.onnx.ml", coefficients=(1.0, 2.0))]
    path = fx.make_model(str(tmp_path / "ml.onnx"), nodes, [("x", "f32", (2, 1))], [("y", "f32", (2, 1))],
                         extra_opsets=[("ai.onnx.ml", 3)])
    with pytest.raises(importers.UnsupportedModel) as e:
        importers.onnx.read(path)
    assert e.value.problems == (("clf", "LinearClassifier",
                                 "domain 'ai.onnx.ml' is not supported (only the default ONNX domain is)"),)
    assert "clf (LinearClassifier)" in str(e.value)


def test_refuse_float8_initializer_by_name(tmp_path):
    t = fx.tensor("w8", "f8e4m3fn", (2, 2), raw=bytes(4))
    path = fx.make_model(str(tmp_path / "f8.onnx"), [fx.node("MatMul", ["x", "w8"], ["y"], name="mm")],
                         [("x", "f32", (2, 2))], [("y", "f32", (2, 2))], [t])
    with pytest.raises(importers.UnsupportedModel) as e:
        importers.onnx.read(path)
    assert e.value.problems[0][0] == "w8" and e.value.problems[0][1] is None
    assert "float8e4m3fn" in e.value.problems[0][2]


def test_every_problem_in_one_error(tmp_path):
    nodes = [fx.node("MatMul", ["x", "w8"], ["h"], name="mm"),
             fx.node("TreeEnsembleRegressor", ["h"], ["y"], name="trees", domain="ai.onnx.ml")]
    path = fx.make_model(str(tmp_path / "many.onnx"), nodes, [("x", "f32", (2, 2))], [("y", "f32", (2, 1))],
                         [fx.tensor("w8", "u8", (2, 2), raw=bytes(4))], opset=11, extra_opsets=[("ai.onnx.ml", 3)])
    with pytest.raises(importers.UnsupportedModel) as e:
        importers.onnx.read(path)
    names = [p[0] for p in e.value.problems]
    assert names == ["many.onnx", "w8", "trees"], names
    assert str(e.value).startswith("3 items of many.onnx cannot be imported:")


def test_not_an_onnx_file(tmp_path):
    p = tmp_path / "junk.onnx"
    p.write_bytes(b"\xff\xff\xff")
    with pytest.raises(ValueError, match="not an ONNX model"):
        importers.onnx.read(str(p))


def test_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        importers.onnx.read(str(tmp_path / "does_not_exist.onnx"))


def test_supported_ops_is_a_list():
    assert isinstance(importers.supported_ops(), list)
