# SPDX-License-Identifier: Apache-2.0
"""`import_model` at the Python boundary (audit parity-tests E, chunk 4).

Ported from the old package's bindings/mojolearn/tests/test_native_import_artifact_boundary.py (last at e8b04101e1^):
the PUBLIC behaviour each old test pinned, through the package under test (`mojolearn_capi.import_model`). The old
test's profile of Python frames (no Python session or program construction) checked a mechanism the generated adapter
no longer has and is not ported. What `importers.onnx.read` answers is python_capi/tests/test_importers_boundary.py;
the reader's and the lowering's correctness are src/checks/native_tests/onnx_reader.mojo and core_import_lower.mojo.

- numpy integer dimensions in `shapes` are admitted as the integers they hold;
- a path and the graph `importers.onnx.read` returned import to the same descriptors and the same output bytes;
- a missing file is a FileNotFoundError carrying errno 2 and the file name;
- an unsupported model is the package's UnsupportedModel (a ValueError) with its `problems` tuple and `source`;
- a path, a dimension or a shape whose Python protocols (`__fspath__`, `__iter__`, `__int__`) would run is refused
  without running them.

The models are written by the old tests' own protobuf writer (tools/oracle/onnx_fixture.py, a testing tool of the
source tree: no `onnx` package needed). PARALLEL PLAN: every test is independent (its own model file under its own
tmp_path), so `pytest -n <cores>` splits them over every core."""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "oracle"))
fx = pytest.importorskip("onnx_fixture")


def _run(program, x):
    name = program.inputs[0][0]
    return np.asarray(program.run({name: x}))


def test_numpy_integer_shapes_are_admitted(tmp_path):
    fixture = fx.write_fixture("linear_layernorm_linear", tmp_path)
    program = ml.import_model(fixture.path, shapes={"x": (np.int64(3), np.int32(6))}, numeric_mode="identical")
    assert tuple(program.inputs[0][1]) == (3, 6)
    assert _run(program, np.ones((3, 6), np.float32)).shape[0] == 3


def test_path_and_read_graph_import_to_the_same_program(tmp_path):
    fixture = fx.write_fixture("linear_layernorm_linear", tmp_path)
    graph = ml.importers.onnx.read(fixture.path)
    direct = ml.import_model(fixture.path, shapes={"x": (3, 6)}, numeric_mode=None)
    retained = ml.import_model(graph, shapes={"x": np.array([3, 6])}, numeric_mode=None)
    assert direct.inputs == retained.inputs and direct.outputs == retained.outputs
    assert direct.input_shapes == retained.input_shapes
    assert direct.input_kinds == retained.input_kinds
    x = np.arange(18, dtype=np.float32).reshape(3, 6)
    assert _run(direct, x).tobytes() == _run(retained, x).tobytes()


def test_missing_file_error_keeps_errno_and_filename(tmp_path):
    path = tmp_path / "missing.onnx"
    with pytest.raises(FileNotFoundError) as error:
        ml.import_model(str(path), shapes=None, numeric_mode=None)
    assert error.value.errno == 2
    assert error.value.filename == str(path)


def test_unsupported_model_class_problems_and_source(tmp_path):
    path = fx.make_model(str(tmp_path / "unsupported.onnx"),
                         [fx.node("Sin", ["x"], ["y"], name="wrong_domain", domain="unsupported.test")],
                         [("x", "f32", (2, 3))], [("y", "f32", (2, 3))], extra_opsets=(("unsupported.test", 1),))
    with pytest.raises(ml.UnsupportedModel) as error:
        ml.import_model(path, shapes=None, numeric_mode=None)
    assert isinstance(error.value, ValueError)
    assert error.value.source == path
    assert isinstance(error.value.problems, tuple) and error.value.problems
    assert "wrong_domain" in str(error.value)
    assert "cannot be imported" in str(error.value)


@pytest.mark.parametrize("field", ["path", "dimensions", "shape_pairs"])
def test_import_admission_does_not_execute_protocols(tmp_path, field):
    calls = []

    class Poison:
        def __fspath__(self):
            calls.append("path")
            raise AssertionError("path callback executed")

        def __iter__(self):
            calls.append("iter")
            raise AssertionError("iteration callback executed")

        def __int__(self):
            calls.append("int")
            raise AssertionError("scalar callback executed")

    source = str(tmp_path / "unused.onnx")
    shapes = None
    if field == "path":
        source = Poison()
    elif field == "dimensions":
        shapes = {"x": (Poison(),)}
    else:
        shapes = [Poison()]
    with pytest.raises((TypeError, ValueError)):
        ml.import_model(source, shapes=shapes, numeric_mode=None)
    assert calls == []
