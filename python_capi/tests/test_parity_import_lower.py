# SPDX-License-Identifier: Apache-2.0
"""import_model at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09): what the old package's
bindings/mojolearn/tests/test_import_lower_native.py (last at e8b04101e1^) held beyond its comparison with the deleted
Python lowering (tests/_lower_oracle.py; that comparison is gone with it). The native check
src/checks/native_tests/core_import_lower.mojo compares the core's lowering of nine stored models with the eager
session word for word; its docstring leaves "the inputs by name ... the refusals and the supported-ops table" to
Python. Ported here:

  - every fixture of the old writer (tools/oracle/onnx_fixture.py FIXTURES) imports at batch 3, runs, answers the
    fixture's own output shapes, and a second run gives the same bytes; a batch axis left open, a wrong-rank shape and
    a shape for a name that is not an input are refused;
  - the three operation sweeps of the old test (elementwise / comparison / reduction / shape ops; normalizations, 1-D
    grouped conv and pools; constants folded at import with float16 / float64 / bfloat16 weights) import and run, the
    same bytes twice (no oracle now: the old test's oracle was the deleted Python lowering);
  - the refusal sweep lists every unsupported node by name, and the nodes that lower since lanes onnx-ops-2 and
    onnx-ops-5 are not listed (the old test's literals).

Names called: python_capi/mojolearn_capi/_generated_functions.py `import_model` (FUNCTIONS['importers'],
FUNCTIONS['']), _generated_estimators.py ImportedProgram.run; _runtime.py UnsupportedModel (mojolearn_capi.importers
.UnsupportedModel, as python_capi/tests/test_importers_boundary.py uses it). The model files are written by the old
tests' protobuf writer (tools/oracle/onnx_fixture.py, a testing tool; no `onnx` package needed).

PARALLEL PLAN: independent tests (each writes into its own tmp_path): `pytest -n <cores>`.
"""
import struct
import sys
from pathlib import Path

import pytest

from _adapter_support import ml

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "oracle"))
fx = pytest.importorskip("onnx_fixture")

importers = ml.importers
BATCH = 3  # odd and small: no board shape


def _outputs(answer):
    if isinstance(answer, dict):
        return [np.asarray(v) for v in answer.values()]
    if isinstance(answer, (list, tuple)):
        return [np.asarray(v) for v in answer]
    return [np.asarray(answer)]


def _inputs(spec, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for name, dtype, shape in spec:
        if dtype in ("i64", "i32"):
            out[name] = rng.integers(0, 3, size=shape).astype(np.int64)
        else:
            out[name] = rng.standard_normal(shape).astype(np.float32)
    return out


def _run_twice(program, feed):
    first = _outputs(program.run(feed))
    second = _outputs(program.run(feed))
    assert len(first) == len(second)
    for u, v in zip(first, second):
        assert u.shape == v.shape and u.dtype == v.dtype and u.tobytes() == v.tobytes()
    return first


@pytest.mark.parametrize("name", sorted(fx.FIXTURES))
def test_fixture_imports_runs_and_refuses_bad_shapes(tmp_path, name):
    f = fx.write_fixture(name, tmp_path)
    iname, idtype, ishape = f.inputs[0]
    shape = (BATCH,) + tuple(ishape[1:])
    program = importers.import_model(f.path, shapes={iname: shape})
    outs = _run_twice(program, _inputs([(iname, idtype, shape)], 5))
    want = f.output_shape(BATCH)
    assert [tuple(o.shape) for o in outs] == [tuple(want[o[0]]) for o in f.outputs]
    with pytest.raises((ValueError, TypeError)):
        importers.import_model(f.path)  # the open batch axis
    with pytest.raises((ValueError, TypeError)):
        importers.import_model(f.path, shapes={iname: (2,)})
    with pytest.raises((ValueError, TypeError)):
        importers.import_model(f.path, shapes={iname: shape, "not_an_input": (1,)})


def _ops_sweep(directory):
    """x [batch, 6]: the elementwise, comparison and reduction ops, Gemm forms and shape ops."""
    n = fx.node
    inits = [fx.weight("gw", (4, 6), 71), fx.weight("gb", (4,), 72), fx.weight("gw2", (6, 4), 73),
             fx.weight("gb2", (1, 4), 74), fx.tensor("two", "i64", (), (2,)), fx.tensor("zero", "f32", (), (0.0,)),
             fx.tensor("lo", "f32", (), (-0.25,)), fx.tensor("split", "i64", (2,), (2, 4)),
             fx.tensor("rs_axes", "i64", (1,), (1,)), fx.tensor("unsq", "i64", (1,), (0,)),
             fx.tensor("exp_shape", "i64", (3,), (2, BATCH, 6)), fx.weight("pw", (1, 6), 75, 0.25)]
    nodes = [n("Gemm", ["x", "gw", "gb"], ["g1"], name="gemm_tb", transB=1, alpha=0.5, beta=2.0),
             n("Gemm", ["x", "gw2", "gb2"], ["g2"], name="gemm_alpha", alpha=1.5),
             n("Neg", ["x"], ["neg"], name="neg"),
             n("LeakyRelu", ["x"], ["lrelu"], name="lrelu", alpha=0.1),
             n("Elu", ["x"], ["elu"], name="elu"),
             n("HardSigmoid", ["x"], ["hsig"], name="hsig"),
             n("Gelu", ["x"], ["gelu"], name="gelu", approximate="tanh"),
             n("Erf", ["x"], ["erf"], name="erf"),
             n("Abs", ["x"], ["ab"], name="abs"),
             n("Sqrt", ["ab"], ["sq"], name="sqrt"),
             n("Exp", ["x"], ["ex"], name="exp"),
             n("Log", ["ex"], ["lg"], name="log"),
             n("Reciprocal", ["ex"], ["rc"], name="recip"),
             n("Floor", ["x"], ["fl"], name="floor"), n("Ceil", ["x"], ["ce"], name="ceil"),
             n("Round", ["x"], ["ro"], name="round"), n("Sin", ["x"], ["si"], name="sin"),
             n("Cos", ["x"], ["co"], name="cos"), n("Sign", ["x"], ["sg"], name="sign"),
             n("HardSwish", ["x"], ["hsw"], name="hswish"), n("Softplus", ["x"], ["spl"], name="softplus"),
             n("Sigmoid", ["x"], ["sgm"], name="sigmoid"), n("Tanh", ["x"], ["th"], name="tanh"),
             n("Max", ["x", "neg", "zero"], ["mx"], name="max3"), n("Min", ["x", "neg"], ["mn"], name="min2"),
             n("Greater", ["x", "zero"], ["gt"], name="gt"), n("Less", ["x", "lo"], ["lt"], name="lt"),
             n("GreaterOrEqual", ["x", "pw"], ["ge"], name="ge"), n("LessOrEqual", ["x", "pw"], ["le"], name="le"),
             n("Equal", ["fl", "ce"], ["eq"], name="eq"), n("And", ["gt", "ge"], ["an"], name="and"),
             n("Or", ["lt", "le"], ["orr"], name="or"), n("Not", ["an"], ["nt"], name="not"),
             n("Where", ["gt", "x", "neg"], ["wh"], name="where"),
             n("Pow", ["x", "two"], ["p2"], name="pow_int"), n("Pow", ["ab", "pw"], ["pt"], name="pow_tensor"),
             n("Clip", ["x", "lo"], ["cl"], name="clip_lo"),
             n("ReduceSum", ["x", "rs_axes"], ["rsum"], name="rsum", keepdims=1),
             n("ReduceMax", ["x"], ["rmax"], name="rmax", axes=(1,), keepdims=0),
             n("ReduceMin", ["x", "rs_axes"], ["rmin"], name="rmin", keepdims=0),
             n("ReduceL2", ["x"], ["rl2"], name="rl2", keepdims=1),
             n("ReduceMean", ["x"], ["rmean"], name="rmean", keepdims=0),
             n("Softmax", ["x"], ["sm0"], name="softmax_0", axis=0),
             n("LogSoftmax", ["x"], ["lsm"], name="log_softmax"),
             n("Split", ["x", "split"], ["s_a", "s_b"], name="split", axis=1),
             n("Concat", ["s_b", "s_a", "s_a"], ["cat"], name="concat", axis=-1),
             n("Transpose", ["cat"], ["tr"], name="transpose"),
             n("Unsqueeze", ["x", "unsq"], ["ux"], name="unsqueeze"),
             n("Expand", ["ux", "exp_shape"], ["xp"], name="expand"),
             n("ArgMax", ["x"], ["am"], name="argmax", axis=1, keepdims=1),
             n("Identity", ["sq"], ["idn"], name="identity")]
    outs = ["g1", "g2", "lrelu", "elu", "hsig", "gelu", "erf", "lg", "rc", "ro", "si", "co", "sg", "hsw", "spl",
            "sgm", "th", "mx", "mn", "eq", "orr", "nt", "wh", "p2", "pt", "cl", "rsum", "rmax", "rmin", "rl2",
            "rmean", "sm0", "lsm", "tr", "xp", "am", "idn"]
    path = fx.make_model(f"{directory}/ops_sweep.onnx", nodes, [("x", "f32", ("batch", 6))],
                         [(o, "i64" if o == "am" else "f32", ()) for o in outs], inits, opset=20)
    return path, len(outs)


def _norms_sweep(directory):
    """x [batch, 4, 6]: instance, group, RMS and layer norms, a 1-D grouped conv, pools on a 4-D view."""
    n = fx.node
    inits = [fx.weight("in_s", (4,), 81), fx.weight("in_b", (4,), 82), fx.weight("gn_s", (4,), 83),
             fx.weight("gn_b", (4,), 84), fx.weight("gg_s", (2,), 85), fx.weight("gg_b", (2,), 86),
             fx.weight("rms_s", (6,), 87), fx.weight("cw", (6, 2, 3), 88), fx.weight("cb", (6,), 89),
             fx.tensor("img", "i64", (4,), (0, 2, 2, 6))]
    nodes = [n("InstanceNormalization", ["x", "in_s", "in_b"], ["inn"], name="inorm", epsilon=1e-4),
             n("GroupNormalization", ["x", "gn_s", "gn_b"], ["gnn"], name="gnorm_c", num_groups=2),
             n("GroupNormalization", ["x", "gg_s", "gg_b"], ["ggn"], name="gnorm_g", num_groups=2),
             n("RMSNormalization", ["x", "rms_s"], ["rms"], name="rms", axis=-1),
             n("Conv", ["x", "cw", "cb"], ["c1"], name="conv1d", kernel_shape=(3,), pads=(1, 1), group=2),
             n("Reshape", ["x", "img"], ["x4"], name="as_image"),
             n("AveragePool", ["x4"], ["ap"], name="avgpool", kernel_shape=(2, 2), strides=(2, 2)),
             n("GlobalAveragePool", ["x4"], ["gap"], name="gap"),
             n("GlobalMaxPool", ["x4"], ["gmp"], name="gmp"),
             n("MaxPool", ["x4"], ["mp"], name="maxpool_same", kernel_shape=(2, 2), strides=(2, 2),
               auto_pad="SAME_UPPER")]
    outs = ["inn", "gnn", "ggn", "rms", "c1", "ap", "gap", "gmp", "mp"]
    path = fx.make_model(f"{directory}/norms_sweep.onnx", nodes, [("x", "f32", ("batch", 4, 6))],
                         [(o, "f32", ()) for o in outs], inits, opset=23)
    return path, len(outs)


def _bf16_words(vals):
    return [struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in vals]


def _consts_sweep(directory):
    """x [batch, 5, 5]: constants folded at import (a constant Gather, ConstantOfShape), Trilu, Pad with a fill
    value, float16 / float64 / bfloat16 weights, a Gemm transB weight in bfloat16."""
    n = fx.node
    table = fx.weight("table", (4, 5), 91)
    inits = [table, fx.tensor("rows", "i64", (3,), (2, 0, -1)), fx.tensor("cs_shape", "i64", (2,), (1, 5)),
             fx.tensor("k1", "i64", (), (1,)), fx.tensor("pads", "i64", (6,), (0, 1, 0, 0, 0, 2)),
             fx.tensor("fill", "f32", (), (0.75,)),
             fx.tensor("h16", "f16", (5,), (0.5, -1.0, 2.0, 0.25, 1.5)),
             fx.tensor("d64", "f64", (5,), (0.1, 0.2, 0.3, 0.4, 0.5)),
             fx.tensor("b16", "bf16", (5,), _bf16_words((1.0, -0.5, 0.25, 2.0, -1.0))),
             fx.tensor("wb16", "bf16", (3, 5), _bf16_words(fx.values(15, 92, 0.5))),
             fx.tensor("flat", "i64", (2,), (-1, 5))]
    nodes = [n("Gather", ["table", "rows"], ["picked"], name="const_gather", axis=0),
             n("ReduceSum", ["picked"], ["psum"], name="const_sum", axes=(0,), keepdims=1),
             n("ConstantOfShape", ["cs_shape"], ["cs"], name="cos_value",
               value=fx.tensor("v", "f32", (1,), (0.125,))),
             n("Add", ["x", "psum"], ["a1"], name="add_folded"),
             n("Add", ["a1", "cs"], ["a2"], name="add_cos"),
             n("Trilu", ["a2", "k1"], ["tu"], name="triu", upper=1),
             n("Trilu", ["a2"], ["tl"], name="tril", upper=0),
             n("Pad", ["tu", "pads", "fill"], ["pd"], name="pad_fill"),
             n("Mul", ["x", "h16"], ["m16"], name="mul_f16"),
             n("Mul", ["m16", "d64"], ["m64"], name="mul_f64"),
             n("Add", ["m64", "b16"], ["mb"], name="add_bf16"),
             n("Reshape", ["mb", "flat"], ["mf"], name="flat"),
             n("Gemm", ["mf", "wb16"], ["gy"], name="gemm_bf16", transB=1)]
    outs = [("tl", "f32", ()), ("pd", "f32", ()), ("gy", "f32", ())]
    path = fx.make_model(f"{directory}/consts_sweep.onnx", nodes, [("x", "f32", ("batch", 5, 5))], outs, inits)
    return path, len(outs)


def _refusal_sweep(directory):
    """One node per subset check, each refused."""
    n = fx.node
    inits = [fx.weight("w", (4, 4, 3, 3), 101), fx.weight("ln_s", (5,), 102), fx.weight("bn", (4,), 103),
             fx.tensor("steps", "i64", (1,), (2,)), fx.tensor("st", "i64", (1,), (0,)),
             fx.tensor("en", "i64", (1,), (4,)), fx.tensor("ax", "i64", (1,), (3,)),
             fx.tensor("pads", "i64", (8,), (0, 0, 1, 1, 0, 0, 1, 1))]
    nodes = [n("Gelu", ["x"], ["o1"], name="gelu_bad", approximate="fast"),
             n("LayerNormalization", ["x", "ln_s"], ["o2"], name="ln_axis", axis=1),
             n("BatchNormalization", ["x", "bn", "bn", "o1", "bn"], ["o3"], name="bn_train", training_mode=1),
             n("Conv", ["x", "w"], ["o4"], name="conv_strides", kernel_shape=(3, 3), strides=(1, 2),
               dilations=(2, 1)),
             n("MaxPool", ["x"], ["o5"], name="pool_rect", kernel_shape=(2, 3), storage_order=1),
             n("AveragePool", ["x"], ["o6"], name="pool_pads", kernel_shape=(2, 2), pads=(2, 0, 0, 0)),
             n("Pad", ["x", "pads"], ["o7"], name="pad_reflect", mode="reflect"),
             n("Slice", ["x", "st", "en", "ax", "steps"], ["o8"], name="slice_steps"),
             n("ArgMax", ["x"], ["o9"], name="argmax_last", axis=1, select_last_index=1),
             n("GroupNormalization", ["x", "bn", "bn"], ["o10"], name="gn_groups", num_groups=3),
             n("Resize", ["x"], ["o11"], name="resize"),
             n("Cast", ["x"], ["o12"], name="cast_int", to=7),
             n("Dropout", ["x"], ["o13", "mask"], name="dropout_mask")]
    outs = [(f"o{k}", "f32", ()) for k in range(1, 12)] + [("o12", "i64", ()), ("o13", "f32", ()),
                                                          ("mask", "bool", ())]
    return fx.make_model(f"{directory}/refusal_sweep.onnx", nodes,
                         [("x", "f32", (2, 4, 6, 6)), ("xb", "bf16", (2, 3))], outs, inits, opset=20)


@pytest.mark.parametrize("sweep, shape", [(_ops_sweep, (BATCH, 6)), (_norms_sweep, (BATCH, 4, 6)),
                                          (_consts_sweep, (BATCH, 5, 5))],
                         ids=["ops_sweep", "norms_sweep", "consts_sweep"])
def test_sweeps_import_and_run(tmp_path, sweep, shape):
    path, count = sweep(str(tmp_path))
    program = importers.import_model(path, shapes={"x": shape})
    outs = _run_twice(program, _inputs([("x", "f32", shape)], 5))
    assert len(outs) == count


def test_refusal_sweep_lists_every_check(tmp_path):
    with pytest.raises(importers.UnsupportedModel) as e:
        importers.import_model(_refusal_sweep(str(tmp_path)))
    msg = str(e.value)
    names = [p[0] for p in e.value.problems]
    assert "xb" in names and "bfloat16 inputs" in msg
    # conv_strides (per-axis strides, dilations) and slice_steps lower since lane onnx-ops-2
    assert "conv_strides" not in names and "slice_steps" not in names, msg
    # a float-to-int64 Cast lowers since lane onnx-ops-5
    assert "cast_int" not in names, msg
    for node in ("gelu_bad", "pool_rect", "pad_reflect", "argmax_last", "resize"):
        assert node in names, (node, msg)
