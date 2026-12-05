# SPDX-License-Identifier: Apache-2.0
"""The Python boundary of ops.Session.scatter_nd and ops.Session.non_max_suppression, and of their ONNX import
(lane onnx-ops-4, 2026-11-29): the parameter names, the admission and the refusals in words, the returned shapes
and dtypes, and the values of ONNX's own small cases (the expected rows are those of the ONNX operator tests'
documented outputs, written here by hand). The fold order and the kernels are checked natively
(checks/native_tests/scatter_nd_nms.mojo) and through device= by the verify lane sequence-onnx-import-ops."""
import inspect

import numpy as np
import pytest

from mojolearn import _backend
from mojolearn import importers
from mojolearn.tests import _onnx_fixture as fx


def _has_entries():
    try:
        return hasattr(_backend.binding("_mojolearn_x_sequence"), "ops_session_call")
    except Exception:
        return False


needs_binding = pytest.mark.skipif(not _has_entries(),
                                   reason="the sequence binding has no ops_session_call entry (rebuild it)")

F = np.float32

# ONNX's NonMaxSuppression test boxes (corners [y1, x1, y2, x2]) and scores
_BOXES = [[0.0, 0.0, 1.0, 1.0], [0.0, 0.1, 1.0, 1.1], [0.0, -0.1, 1.0, 0.9],
          [0.0, 10.0, 1.0, 11.0], [0.0, 10.1, 1.0, 11.1], [0.0, 100.0, 1.0, 101.0]]
_CENTER = [[0.5, 0.5, 1.0, 1.0], [0.5, 0.6, 1.0, 1.0], [0.5, 0.4, 1.0, 1.0],
           [0.5, 10.5, 1.0, 1.0], [0.5, 10.6, 1.0, 1.0], [0.5, 100.5, 1.0, 1.0]]
_SCORES = [0.9, 0.75, 0.6, 0.95, 0.5, 0.3]


def _i32(a):
    a = np.asarray(a)
    return a if a.dtype == np.int32 else a.view(np.int32)


@pytest.mark.parametrize("name, expected", [
    ("scatter_nd", ["self", "data", "indices", "updates", "reduction"]),
    ("non_max_suppression", ["self", "boxes", "scores", "max_output_boxes_per_class", "iou_threshold",
                             "score_threshold", "center_point_box"]),
])
def test_parameter_names(name, expected):
    from mojolearn import ops
    params = inspect.signature(getattr(ops.Session, name)).parameters
    assert list(params) == expected
    if name == "scatter_nd":
        assert params["reduction"].default == "none"
    else:
        assert params["max_output_boxes_per_class"].default == 0
        assert params["iou_threshold"].default == 0.0
        assert params["score_threshold"].default is None
        assert params["center_point_box"].default == 0


@needs_binding
@pytest.mark.parametrize("data, indices, updates, reduction, want", [
    # ONNX's first ScatterND example
    (np.arange(1, 9), [[4], [3], [1], [7]], [9, 10, 11, 12], "none", [1, 11, 3, 10, 9, 6, 7, 12]),
    # a repeated index: the last update wins
    (np.zeros(4), [[1], [1], [2]], [5, 6, 7], "none", [0, 6, 7, 0]),
    (np.ones(4), [[0], [0], [3]], [2, 3, 4], "add", [6, 1, 1, 5]),
    (np.full(3, 2.0), [[1], [1]], [3, 4], "mul", [2, 24, 2]),
    (np.full(3, 5.0), [[0], [0], [2]], [3, 7, 6], "min", [3, 5, 5]),
    (np.ones(3), [[2], [2]], [4, 9], "max", [1, 1, 9]),
    # a negative position counts from the end
    (np.arange(4), [[-1]], [9], "none", [0, 1, 2, 9]),
])
def test_scatter_nd_values(data, indices, updates, reduction, want):
    from mojolearn import ops
    with ops.Session() as s:
        y = s.scatter_nd(s.tensor(np.asarray(data, dtype=F)), s.tensor(np.asarray(indices, dtype=F)),
                         s.tensor(np.asarray(updates, dtype=F)), reduction)
        # a 1-D array is a one-column tensor of the session: compare the words in order
        np.testing.assert_array_equal(s.numpy(y).reshape(-1), np.asarray(want, dtype=F))


@needs_binding
def test_scatter_nd_slices_and_refusals():
    from mojolearn import ops
    with ops.Session() as s:
        data = s.tensor(np.zeros((2, 2, 2), dtype=F))
        idx = s.tensor(np.array([[0, 1], [1, 0]], dtype=F))
        upd = s.tensor(np.array([[1, 2], [3, 4]], dtype=F))
        want = np.zeros((2, 2, 2), dtype=F)
        want[0, 1] = (1, 2)
        want[1, 0] = (3, 4)
        np.testing.assert_array_equal(s.numpy(s.scatter_nd(data, idx, upd)), want)
        x = s.tensor(np.zeros(4, dtype=F))
        one = s.tensor(np.array([1.0], dtype=F))
        with pytest.raises(ValueError, match="reduction must be 'none', 'add', 'mul', 'min' or 'max'"):
            s.scatter_nd(x, s.tensor(np.array([[1.0]], dtype=F)), one, "sum")
        with pytest.raises(TypeError, match="reduction must be a string"):
            s.scatter_nd(x, s.tensor(np.array([[1.0]], dtype=F)), one, 1)
        with pytest.raises(ValueError, match="names a position outside"):
            s.scatter_nd(x, s.tensor(np.array([[4.0]], dtype=F)), one)
        with pytest.raises(ValueError, match="must be floating-point tensors"):
            s.scatter_nd(x, s.ids(np.array([[1]])), one)
        with pytest.raises(ValueError, match="updates must have the shape"):
            s.scatter_nd(x, s.tensor(np.array([[1.0]], dtype=F)), s.tensor(np.ones(2, dtype=F)))


def _nms(s, boxes, scores, *args, **kw):
    sel, count = s.non_max_suppression(s.tensor(np.asarray(boxes, dtype=F)), s.tensor(np.asarray(scores, dtype=F)),
                                       *args, **kw)
    return _i32(s.numpy(sel)), _i32(s.numpy(count))


@needs_binding
@pytest.mark.parametrize("boxes, scores, args, kw, want", [
    # ONNX nonmaxsuppression_suppress_by_IOU_and_scores: two kept of the three rows
    ([_BOXES], [[_SCORES]], (3, 0.5, 0.4), {}, [[0, 0, 3], [0, 0, 0], [-1, -1, -1]]),
    # ONNX nonmaxsuppression_center_point_box_format
    ([_CENTER], [[_SCORES]], (3, 0.5, 0.0), {"center_point_box": 1}, [[0, 0, 3], [0, 0, 0], [0, 0, 5]]),
    # ONNX nonmaxsuppression_two_batches
    ([_BOXES, _BOXES], [[_SCORES], [_SCORES]], (2, 0.5, 0.0), {}, [[0, 0, 3], [0, 0, 0], [1, 0, 3], [1, 0, 0]]),
    # ONNX nonmaxsuppression_two_classes
    ([_BOXES], [[_SCORES, _SCORES]], (2, 0.5, 0.0), {}, [[0, 0, 3], [0, 0, 0], [0, 1, 3], [0, 1, 0]]),
    # the second class keeps one box: its row follows the first class's two, the padding comes last
    ([_BOXES], [[_SCORES, [0.1, 0.1, 0.1, 0.95, 0.1, 0.1]]], (3, 0.5, 0.4), {},
     [[0, 0, 3], [0, 0, 0], [0, 1, 3], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]),
    # no score threshold: every box is a candidate (ONNX nonmaxsuppression_suppress_by_IOU)
    ([_BOXES], [[_SCORES]], (3, 0.5), {}, [[0, 0, 3], [0, 0, 0], [0, 0, 5]]),
    # max_output_boxes_per_class 0 (the ONNX default): nothing is selected, one padding row
    ([_BOXES], [[_SCORES]], (), {}, [[-1, -1, -1]]),
])
def test_non_max_suppression_values(boxes, scores, args, kw, want):
    from mojolearn import ops
    with ops.Session() as s:
        sel, count = _nms(s, boxes, scores, *args, **kw)
    want = np.asarray(want, dtype=np.int32)
    np.testing.assert_array_equal(sel, want)
    assert count.shape == (1,) and int(count[0]) == int((want[:, 0] >= 0).sum())


@needs_binding
def test_non_max_suppression_refusals():
    from mojolearn import ops
    with ops.Session() as s:
        boxes = s.tensor(np.asarray([_BOXES], dtype=F))
        scores = s.tensor(np.asarray([[_SCORES]], dtype=F))
        with pytest.raises(ValueError, match="boxes must have the shape"):
            s.non_max_suppression(s.tensor(np.ones((1, 6, 3), dtype=F)), scores, 3)
        with pytest.raises(ValueError, match="scores must have the shape"):
            s.non_max_suppression(boxes, s.tensor(np.ones((1, 1, 5), dtype=F)), 3)
        with pytest.raises(ValueError, match="center_point_box must be 0 or 1"):
            s.non_max_suppression(boxes, scores, 3, center_point_box=2)
        with pytest.raises(ValueError, match="max_output_boxes_per_class must be >= 0"):
            s.non_max_suppression(boxes, scores, -1)
        with pytest.raises(TypeError, match="iou_threshold"):
            s.non_max_suppression(boxes, scores, 3, iou_threshold="0.5")


def _nms_model(path, read_by_another):
    inits = [fx.tensor("boxes", "f32", (1, 6, 4), [v for b in _BOXES for v in b]),
             fx.tensor("idx", "i64", (3, 1), (1, 1, 3)),
             fx.tensor("mo", "i64", (1,), (3,)), fx.tensor("iou", "f32", (1,), (0.5,)),
             fx.tensor("st", "f32", (1,), (0.4,))]
    nodes = [fx.node("ScatterND", ["x", "idx", "u"], ["y"], name="scatter_add", reduction="add"),
             fx.node("NonMaxSuppression", ["boxes", "scores", "mo", "iou", "st"], ["sel"], name="nms")]
    outputs = [("y", "f32", (4, 2)), ("sel", "i64", ("n", 3))]
    if read_by_another:
        nodes.append(fx.node("Cast", ["sel"], ["self"], name="read_sel", to=1))
        outputs = [("y", "f32", (4, 2)), ("self", "f32", ("n", 3))]
    return fx.make_model(path, nodes, [("x", "f32", (4, 2)), ("u", "f32", (3, 2)), ("scores", "f32", (1, 1, 6))],
                         outputs, inits)


@needs_binding
def test_import_scatter_nd_and_nms(tmp_path):
    prog = importers.import_model(_nms_model(str(tmp_path / "scatter_nms.onnx"), False))
    assert [o[0] for o in prog.outputs] == ["y", "sel"]
    assert tuple(prog.outputs[1][1]) == (3, 3) and prog.outputs[1][2] == "int32"
    x = np.arange(8, dtype=F).reshape(4, 2)
    u = np.array([[1, 2], [3, 4], [5, 6]], dtype=F)
    y, sel = prog.run(x, u, np.asarray([[_SCORES]], dtype=F))
    want = x.copy()
    want[1] += u[0] + u[1]
    want[3] += u[2]
    np.testing.assert_array_equal(np.asarray(y), want)
    np.testing.assert_array_equal(_i32(sel), np.array([[0, 0, 3], [0, 0, 0], [-1, -1, -1]], dtype=np.int32))


@needs_binding
def test_import_a_reader_of_nms(tmp_path):
    # lane onnx-ops-5: a node reading selected_indices is imported (autograd/import_padded.mojo); a Cast keeps the
    # rows, and the output's rows past the selected count are set to 0 (a float output)
    path = _nms_model(str(tmp_path / "nms_read.onnx"), True)
    prog = importers.import_model(path)
    assert tuple(prog.outputs[1][1]) == (3, 3) and prog.outputs[1][2] == "float32"
    x = np.zeros((4, 2), dtype=F)
    u = np.zeros((3, 2), dtype=F)
    _, rows = prog.run(x, u, np.asarray([[_SCORES]], dtype=F))
    np.testing.assert_array_equal(np.asarray(rows), np.array([[0, 0, 3], [0, 0, 0], [0, 0, 0]], dtype=F))


@needs_binding
def test_masked_fill_of_a_scalar_follows_pytorch_with_several_true_positions(tmp_path):
    # lane onnx-ops-4 (Andrew, 2026-11-29: kept recognised): Where(Cast(m), Reshape(f(x[m]), []), base) with more
    # than one true position, which ONNX leaves undefined (its Reshape of several values to a scalar fails), is
    # imported as PyTorch's masked fill: every true position gets its own f(x), here -x
    inits = [fx.tensor("zero", "f32", (), (0.0,)), fx.tensor("scalar", "i64", (0,), ()),
             fx.tensor("base", "f32", (2, 3), (7.0,) * 6)]
    nodes = [fx.node("Greater", ["x", "zero"], ["m"], name="positive"),
             fx.node("NonZero", ["m"], ["nz"], name="nz"),
             fx.node("Transpose", ["nz"], ["t"], name="t", perm=(1, 0)),
             fx.node("GatherND", ["x", "t"], ["g"], name="g"),
             fx.node("Neg", ["g"], ["v"], name="neg"),
             fx.node("Reshape", ["v", "scalar"], ["r"], name="to_scalar"),
             fx.node("Cast", ["m"], ["cm"], name="cast_m", to=9),
             fx.node("Where", ["cm", "r", "base"], ["y"], name="masked_fill")]
    path = fx.make_model(str(tmp_path / "masked_fill.onnx"), nodes, [("x", "f32", (2, 3))],
                         [("y", "f32", (2, 3))], inits)
    prog = importers.import_model(path)
    x = np.array([[1.5, -2.0, 0.25], [3.0, 0.0, 4.0]], dtype=F)  # four true positions
    want = np.where(x > 0, -x, F(7.0)).astype(F)
    np.testing.assert_array_equal(np.asarray(prog.run(x)), want)
