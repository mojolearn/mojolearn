# SPDX-License-Identifier: Apache-2.0
"""The Python boundary of lane onnx-ops-5 (2026-11-29): the readers of an imported NonMaxSuppression output, a
Gather by computed indices, a Cast of floats to integers or bool, the dilated AveragePool and ceil_mode's dropped
last window, a seeded Bernoulli, and ScatterND's gradient through ops.Session. Every expected value is written here
by hand (ONNX's own NonMaxSuppression test boxes; small pools and gathers worked out on paper). The kernels are
checked natively (checks/native_tests/onnx_ops_5.mojo) and through device= by the verify lanes
sequence-onnx-import-readers and ops-scatter-nd-grad (tools/identity_lanes/onnx_ops_5.py)."""
import numpy as np
import pytest

from mojolearn import _backend
from mojolearn import importers
from mojolearn.importers import UnsupportedModel
from mojolearn.tests import _onnx_fixture as fx


def _has_entries():
    try:
        return hasattr(_backend.binding("_mojolearn_x_sequence"), "ops_session_call")
    except Exception:
        return False


needs_binding = pytest.mark.skipif(not _has_entries(),
                                   reason="the sequence binding has no ops_session_call entry (rebuild it)")

F = np.float32

# ONNX's NonMaxSuppression test boxes (corners [y1, x1, y2, x2]) and scores: with max 3, iou 0.5 and score
# threshold 0.4 the selection is box 3 then box 0 (ONNX nonmaxsuppression_suppress_by_IOU_and_scores)
_BOXES = [[0.0, 0.0, 1.0, 1.0], [0.0, 0.1, 1.0, 1.1], [0.0, -0.1, 1.0, 0.9],
          [0.0, 10.0, 1.0, 11.0], [0.0, 10.1, 1.0, 11.1], [0.0, 100.0, 1.0, 101.0]]
_SCORES = [0.9, 0.75, 0.6, 0.95, 0.5, 0.3]


def _nms_inits():
    return [fx.tensor("boxes", "f32", (1, 6, 4), [v for b in _BOXES for v in b]),
            fx.tensor("mo", "i64", (1,), (3,)), fx.tensor("iou", "f32", (1,), (0.5,)),
            fx.tensor("st", "f32", (1,), (0.4,)), fx.tensor("two_s", "i64", (), (2,)),
            fx.tensor("zero_s", "i64", (), (0,)), fx.tensor("ax0", "i64", (1,), (0,)),
            fx.tensor("one1", "i64", (1,), (1,)), fx.tensor("z0", "i64", (1,), (0,)),
            fx.tensor("e2", "i64", (1,), (2,))]


def _nms_readers(path):
    n = fx.node
    nodes = [n("NonMaxSuppression", ["boxes", "scores", "mo", "iou", "st"], ["sel"], name="nms"),
             n("Gather", ["sel", "two_s"], ["bidx"], name="box_column", axis=1),
             n("Squeeze", ["boxes", "ax0"], ["b2"], name="boxes_2d"),
             n("Gather", ["b2", "bidx"], ["picked"], name="boxes_by_index", axis=0),
             n("GatherND", ["scores", "sel"], ["psc"], name="scores_by_index"),
             n("Shape", ["sel"], ["shp"], name="shape_sel"),
             n("Gather", ["shp", "zero_s"], ["count"], name="count", axis=0),
             n("Unsqueeze", ["count", "ax0"], ["c1"], name="count_1d"),
             n("Concat", ["c1", "one1"], ["cs"], name="count_shape", axis=0),
             n("ConstantOfShape", ["cs"], ["ones"], name="ones",
               value=fx.tensor("v", "f32", (1,), (1.0,))),
             n("Slice", ["sel", "z0", "e2", "ax0"], ["top"], name="top_two")]
    outs = [("picked", "f32", ("n", 4)), ("psc", "f32", ("n",)), ("count", "i64", ()), ("ones", "f32", ("n", 1)),
            ("top", "i64", ("m", 3))]
    return fx.make_model(path, nodes, [("scores", "f32", (1, 1, 6))], outs, _nms_inits())


@needs_binding
def test_nms_readers_keep_onnx_rows_and_pad_the_rest(tmp_path):
    prog = importers.import_model(_nms_readers(str(tmp_path / "readers.onnx")))
    assert [o[0] for o in prog.outputs] == ["picked", "psc", "count", "ones", "top"]
    assert tuple(prog.outputs[0][1]) == (3, 4) and tuple(prog.outputs[3][1]) == (3, 1)
    picked, psc, count, ones, top = prog.run(np.asarray([[_SCORES]], dtype=F))
    np.testing.assert_array_equal(np.asarray(picked), np.asarray([_BOXES[3], _BOXES[0], [0, 0, 0, 0]], dtype=F))
    np.testing.assert_array_equal(np.asarray(psc), np.asarray([0.95, 0.9, 0.0], dtype=F))
    assert float(np.asarray(count)) == 2.0  # the selected count, computed on the device
    np.testing.assert_array_equal(np.asarray(ones), np.asarray([[1], [1], [0]], dtype=F))
    np.testing.assert_array_equal(np.asarray(top), np.asarray([[0, 0, 3], [0, 0, 0]], dtype=F))


def test_nms_readers_refused_by_name(tmp_path):
    n = fx.node
    nodes = [n("NonMaxSuppression", ["boxes", "scores", "mo", "iou", "st"], ["sel"], name="nms"),
             n("Cast", ["sel"], ["self"], name="as_float", to=1),
             n("ReduceSum", ["self", "z0"], ["total"], name="sum_rows", keepdims=0),
             n("Gather", ["sel", "zero_s"], ["first"], name="first_row", axis=0)]
    path = fx.make_model(str(tmp_path / "refused.onnx"), nodes, [("scores", "f32", (1, 1, 6))],
                         [("total", "f32", (3,)), ("first", "i64", (3,))], _nms_inits())
    with pytest.raises(UnsupportedModel) as e:
        importers.import_model(path)
    names = [p[0] for p in e.value.problems]
    msg = str(e.value)
    assert "sum_rows" in names and "first_row" in names, msg
    assert "a reduction over the selected rows is not supported" in msg
    assert "by fixed positions" in msg
    assert "as_float" not in names and "nms" not in names, msg


@needs_binding
def test_gather_by_computed_indices_and_float_casts(tmp_path):
    # Mirai's embedding lookup: Gather(table, Cast(float values, int64)); a negative index counts from the end
    n = fx.node
    inits = [fx.tensor("table", "f32", (5, 2), [float(v) for v in range(10)]),
             fx.tensor("three", "f32", (), (3.0,))]
    nodes = [n("Mul", ["x", "three"], ["x3"], name="scale"),
             n("Cast", ["x3"], ["ids"], name="to_int64", to=7),
             n("Gather", ["table", "ids"], ["emb"], name="lookup", axis=0),
             n("Cast", ["x"], ["nz"], name="to_bool", to=9)]
    path = fx.make_model(str(tmp_path / "gather.onnx"), nodes, [("x", "f32", (2, 3))],
                         [("emb", "f32", (2, 3, 2)), ("ids", "i64", (2, 3)), ("nz", "bool", (2, 3))], inits)
    prog = importers.import_model(path)
    x = np.asarray([[-0.2, -0.4, 1.0], [-1.0, 0.0, 0.5]], dtype=F)
    emb, ids, nz = prog.run(x)
    want_ids = np.asarray([[0, -1, 3], [-3, 0, 1]], dtype=F)  # truncated toward zero
    np.testing.assert_array_equal(np.asarray(ids), want_ids)
    assert not np.signbit(np.asarray(ids)[0, 0]), "a truncated -0.6 is the integer 0's word (+0.0), not -0.0"
    table = np.arange(10, dtype=F).reshape(5, 2)
    np.testing.assert_array_equal(np.asarray(emb), table[want_ids.astype(np.int64)])
    np.testing.assert_array_equal(np.asarray(nz), np.asarray([[1, 1, 1], [1, 0, 1]], dtype=F))


def _pools(path):
    n = fx.node
    nodes = [n("AveragePool", ["x"], ["d0"], name="avg_dil", kernel_shape=(3,), dilations=(2,)),
             n("AveragePool", ["x"], ["d1"], name="avg_dil_incl", kernel_shape=(3,), dilations=(2,), pads=(1, 1),
               count_include_pad=1),
             n("AveragePool", ["x"], ["d2"], name="avg_dil_excl", kernel_shape=(3,), dilations=(2,), pads=(1, 1)),
             n("MaxPool", ["y"], ["m"], name="max_ceil", kernel_shape=(2,), strides=(2,), pads=(0, 1), ceil_mode=1),
             n("AveragePool", ["y"], ["a"], name="avg_ceil", kernel_shape=(2,), strides=(2,), pads=(0, 1),
               ceil_mode=1)]
    outs = [("d0", "f32", (1, 1, 3)), ("d1", "f32", (1, 1, 5)), ("d2", "f32", (1, 1, 5)), ("m", "f32", (1, 1, 2)),
            ("a", "f32", (1, 1, 2))]
    return fx.make_model(path, nodes, [("x", "f32", (1, 1, 7)), ("y", "f32", (1, 1, 4))], outs, opset=19)


@needs_binding
def test_dilated_average_pool_and_the_dropped_ceil_window(tmp_path):
    prog = importers.import_model(_pools(str(tmp_path / "pools.onnx")))
    x = np.arange(7, dtype=F).reshape(1, 1, 7)
    y = np.asarray([1, 2, 3, 4], dtype=F).reshape(1, 1, 4)
    d0, d1, d2, m, a = prog.run(x, y)
    np.testing.assert_array_equal(np.asarray(d0).ravel(), np.asarray([2, 3, 4], dtype=F))
    np.testing.assert_array_equal(np.asarray(d1).ravel(),
                                  np.asarray([F(4) / F(3), 2, 3, 4, F(8) / F(3)], dtype=F))
    np.testing.assert_array_equal(np.asarray(d2).ravel(), np.asarray([2, 2, 3, 4, 4], dtype=F))
    # ONNX drops the window that would start in the end padding: two windows, [1, 2] and [3, 4]
    np.testing.assert_array_equal(np.asarray(m).ravel(), np.asarray([2, 4], dtype=F))
    np.testing.assert_array_equal(np.asarray(a).ravel(), np.asarray([1.5, 3.5], dtype=F))


def _bernoulli(path, seed):
    n = fx.node
    attrs = {} if seed is None else {"seed": seed}
    nodes = [n("Sigmoid", ["x"], ["p"], name="prob"), n("Bernoulli", ["p"], ["b"], name="sample", **attrs)]
    return fx.make_model(path, nodes, [("x", "f32", (4, 16))], [("b", "f32", (4, 16))])


@needs_binding
def test_seeded_bernoulli_is_our_stream(tmp_path):
    path = _bernoulli(str(tmp_path / "bern.onnx"), 3.0)
    x = np.linspace(-3.0, 3.0, 64, dtype=F).reshape(4, 16)
    first = np.asarray(importers.import_model(path).run(x))
    again = np.asarray(importers.import_model(path).run(x))
    assert set(np.unique(first)).issubset({0.0, 1.0})
    np.testing.assert_array_equal(first, again)  # the same draw on every run and import
    other = np.asarray(importers.import_model(_bernoulli(str(tmp_path / "bern7.onnx"), 7.0)).run(x))
    assert not np.array_equal(first, other)


def test_unseeded_bernoulli_stays_refused(tmp_path):
    with pytest.raises(UnsupportedModel) as e:
        importers.import_model(_bernoulli(str(tmp_path / "bern_none.onnx"), None))
    assert "sample" in [p[0] for p in e.value.problems]
    assert "when it has a seed attribute" in str(e.value)


@needs_binding
def test_scatter_nd_gradient_none_and_add():
    from mojolearn import ops
    data0 = np.asarray([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=F)
    upd0 = np.asarray([[10, 20], [30, 40], [50, 60]], dtype=F)
    rows = np.asarray([[1], [1], [2]], dtype=F)  # row 1 twice
    with ops.Session(record=True) as s:
        data = s.tensor(data0, requires_grad=True)
        upd = s.tensor(upd0, requires_grad=True)
        y = s.scatter_nd(data, s.tensor(rows), upd, "none")
        s.backward(s.mse(y, s.tensor(np.zeros((4, 2), dtype=F))))
        gd, gu = s.grad(data), s.grad(upd)
    # mse's gradient is 2 y / 8 = y / 4; with 'none' the replaced rows of data and the overwritten update take 0
    np.testing.assert_array_equal(np.asarray(gd), np.asarray([[0.25, 0.5], [0, 0], [0, 0], [1.75, 2]], dtype=F))
    np.testing.assert_array_equal(np.asarray(gu), np.asarray([[0, 0], [7.5, 10], [12.5, 15]], dtype=F))
    with ops.Session(record=True) as s:
        data = s.tensor(data0, requires_grad=True)
        upd = s.tensor(upd0, requires_grad=True)
        y = s.scatter_nd(data, s.tensor(rows), upd, "add")
        s.backward(s.mse(y, s.tensor(np.zeros((4, 2), dtype=F))))
        gd, gu = s.grad(data), s.grad(upd)
    yw = np.asarray([[1, 2], [43, 64], [55, 66], [7, 8]], dtype=F) / F(4)
    np.testing.assert_array_equal(np.asarray(gd), yw)
    np.testing.assert_array_equal(np.asarray(gu), yw[[1, 1, 2]])
    with ops.Session(record=True) as s:
        data = s.tensor(data0, requires_grad=True)
        with pytest.raises(ValueError, match="no gradient is defined through ScatterND with reduction"):
            s.scatter_nd(data, s.tensor(rows), s.tensor(upd0), "mul")
