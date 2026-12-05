# SPDX-License-Identifier: Apache-2.0
"""Write the model files and weights of checks/native_tests/core_import_lower.mojo.

The check replaced functions of bindings/mojolearn/tests/test_import_lower.py
that import an ONNX model and compare its program with the eager session
composition. The models are written by bindings/mojolearn/tests/_onnx_fixture.py
(pure Python: a protobuf encoder and fixed-seed weights, no ``onnx``, no
``torch``, no compiled Mojolearn binding; it is loaded here by path so that
``import mojolearn`` never runs). For each model this stores, under
``checks/native_tests/fixtures/import_lower/``:

* ``<model>.onnx``: the model file, the bytes the Python test wrote;
* ``<model>-<initializer>.f32``: the raw little-endian float32 words of each
  initializer the eager reference uploads (the test's ``_init(f, name)``).

The three models that lived in the test (``mixed``, ``grouped_conv``,
``padded_pools``) moved here unchanged. The models are independent and are
written one per process across the host cores (``os.cpu_count()`` workers).

    python tools/import_lower_native_fixtures.py
"""
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checks" / "native_tests" / "fixtures" / "import_lower"
_FX_PATH = ROOT / "bindings" / "mojolearn" / "tests" / "_onnx_fixture.py"


def _fx():
    spec = importlib.util.spec_from_file_location("_onnx_fixture_standalone", _FX_PATH)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod  # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


def _mixed(fx, directory):
    """x [batch, 7] -> Slice [:, 1:6] -> Gather columns (0, 2, 3) -> Clip(-0.5, 0.5) -> Pow 2 -> Add a [3]
    bias -> ReduceMean over axis 1 (keepdims 0) [batch]; the clipped values also go through Softmax
    (axis 1) and ArgMax (axis 1, keepdims 0) [batch]."""
    inits = [fx.tensor("starts", "i64", (1,), (1,)), fx.tensor("ends", "i64", (1,), (6,)),
             fx.tensor("axes", "i64", (1,), (1,)), fx.tensor("cols", "i64", (3,), (0, 2, 3)),
             fx.tensor("lo", "f32", (), (-0.5,)), fx.tensor("hi", "f32", (), (0.5,)),
             fx.tensor("two", "i64", (), (2,)), fx.weight("bias", (3,), 41), fx.tensor("mean_axes", "i64", (1,), (1,))]
    nodes = [fx.node("Slice", ["x", "starts", "ends", "axes"], ["xs"], name="slice"),
             fx.node("Gather", ["xs", "cols"], ["xg"], name="gather", axis=1),
             fx.node("Clip", ["xg", "lo", "hi"], ["xc"], name="clip"),
             fx.node("Pow", ["xc", "two"], ["xp"], name="pow"),
             fx.node("Add", ["xp", "bias"], ["xb"], name="bias"),
             fx.node("ReduceMean", ["xb", "mean_axes"], ["m"], name="mean", keepdims=0),
             fx.node("Softmax", ["xc"], ["p"], name="softmax", axis=1),
             fx.node("ArgMax", ["xc"], ["a"], name="argmax", axis=1, keepdims=0)]
    return fx._write(directory, "mixed.onnx", nodes, [("x", "f32", ("batch", 7))],
                     [("m", "f32", ("batch",)), ("p", "f32", ("batch", 3)), ("a", "i64", ("batch",))], inits,
                     lambda b: {"m": (b,), "p": (b, 3), "a": (b,)}, opset=18)


def _grouped_conv(fx, directory):
    """x [batch, 4, 8, 9] -> Conv group=2, weight [6, 2, 3, 3], bias, strides 2, auto_pad
    SAME_UPPER (pads (0, 1, 1, 1): the odd total of the height at the end) [batch, 6, 4, 5] ->
    depthwise Conv group=6, weight [6, 1, 3, 3], pads 1, no bias [batch, 6, 4, 5]."""
    inits = [fx.weight("gw", (6, 2, 3, 3), 61), fx.weight("gb", (6,), 62), fx.weight("dw", (6, 1, 3, 3), 63)]
    nodes = [fx.node("Conv", ["x", "gw", "gb"], ["g"], name="conv_g2", kernel_shape=(3, 3), strides=(2, 2),
                     auto_pad="SAME_UPPER", group=2),
             fx.node("Conv", ["g", "dw"], ["y"], name="conv_dw", kernel_shape=(3, 3), pads=(1, 1, 1, 1), group=6)]
    return fx._write(directory, "grouped_conv.onnx", nodes, [("x", "f32", ("batch", 4, 8, 9))],
                     [("y", "f32", ("batch", 6, 4, 5))], inits, lambda b: {"y": (b, 6, 4, 5)})


def _padded_pools(fx, directory):
    """x [batch, 3, 7, 8] -> MaxPool 3 strides 2 pads 1 [batch, 3, 4, 4]; AveragePool 3 strides 2
    auto_pad SAME_LOWER (pads (1, 1, 1, 0)), count_include_pad 0 [batch, 3, 4, 4]; AveragePool 3
    strides 2 pads 1, count_include_pad 1 [batch, 3, 4, 4]."""
    nodes = [fx.node("MaxPool", ["x"], ["m"], name="max_p1", kernel_shape=(3, 3), strides=(2, 2),
                     pads=(1, 1, 1, 1)),
             fx.node("AveragePool", ["x"], ["a0"], name="avg_same", kernel_shape=(3, 3), strides=(2, 2),
                     auto_pad="SAME_LOWER"),
             fx.node("AveragePool", ["x"], ["a1"], name="avg_incl", kernel_shape=(3, 3), strides=(2, 2),
                     pads=(1, 1, 1, 1), count_include_pad=1)]
    outs = [(o, "f32", ("batch", 3, 4, 4)) for o in ("m", "a0", "a1")]
    return fx._write(directory, "padded_pools.onnx", nodes, [("x", "f32", ("batch", 3, 7, 8))], outs, [],
                     lambda b: {o: (b, 3, 4, 4) for o in ("m", "a0", "a1")})


def _wide_windows(fx, directory):
    """lane onnx-ops-2: x [batch, 2, 7, 8] ->
    m   MaxPool kernel (2, 3), strides (1, 2), dilations (2, 1), pads (1, 0, 0, 1)    [batch, 2, 6, 4]
    a0  AveragePool kernel (3, 2), strides (2, 1), pads (1, 1, 1, 0), count_include_pad 0 [batch, 2, 4, 8]
    a1  AveragePool kernel 3, strides 2, pads 1, ceil_mode 1, count_include_pad 1    [batch, 2, 4, 5]
    c   Conv weight [3, 2, 3, 2], strides (2, 1), dilations (1, 2), pads (1, 0, 1, 1)   [batch, 3, 4, 7]
    t   ConvTranspose weight [2, 3, 3, 3], bias, strides 2, pads 1, output_padding (1, 0) [batch, 3, 14, 15]
    s   Slice axis 3, starts -1, ends -9, steps -2 (positions 7, 5, 3, 1)               [batch, 2, 7, 4]
    r   Tile repeats (1, 2, 1, 1)                                                       [batch, 4, 7, 8]
    v, i  TopK K 3 on the last axis, largest                                           [batch, 2, 7, 3]"""
    inits = [fx.weight("cw", (3, 2, 3, 2), 71), fx.weight("ct", (2, 3, 3, 3), 72), fx.weight("ctb", (3,), 73),
             fx.tensor("st", "i64", (1,), (-1,)), fx.tensor("en", "i64", (1,), (-9,)),
             fx.tensor("ax", "i64", (1,), (3,)), fx.tensor("sp", "i64", (1,), (-2,)),
             fx.tensor("reps", "i64", (4,), (1, 2, 1, 1)), fx.tensor("k", "i64", (1,), (3,))]
    nodes = [fx.node("MaxPool", ["x"], ["m"], name="max_rect", kernel_shape=(2, 3), strides=(1, 2),
                     dilations=(2, 1), pads=(1, 0, 0, 1)),
             fx.node("AveragePool", ["x"], ["a0"], name="avg_rect", kernel_shape=(3, 2), strides=(2, 1),
                     pads=(1, 1, 1, 0)),
             fx.node("AveragePool", ["x"], ["a1"], name="avg_ceil", kernel_shape=(3, 3), strides=(2, 2),
                     pads=(1, 1, 1, 1), ceil_mode=1, count_include_pad=1),
             fx.node("Conv", ["x", "cw"], ["c"], name="conv_dil", kernel_shape=(3, 2), strides=(2, 1),
                     dilations=(1, 2), pads=(1, 0, 1, 1)),
             fx.node("ConvTranspose", ["x", "ct", "ctb"], ["t"], name="convt", kernel_shape=(3, 3),
                     strides=(2, 2), pads=(1, 1, 1, 1), output_padding=(1, 0)),
             fx.node("Slice", ["x", "st", "en", "ax", "sp"], ["s"], name="slice_rev"),
             fx.node("Tile", ["x", "reps"], ["r"], name="tile"),
             fx.node("TopK", ["x", "k"], ["v", "i"], name="topk", axis=-1, largest=1, sorted=1)]
    shapes = {"m": (2, 6, 4), "a0": (2, 4, 8), "a1": (2, 4, 5), "c": (3, 4, 7), "t": (3, 14, 15),
              "s": (2, 7, 4), "r": (4, 7, 8), "v": (2, 7, 3), "i": (2, 7, 3)}
    order = ("m", "a0", "a1", "c", "t", "s", "r", "v", "i")
    outs = [(o, "i64" if o == "i" else "f32", ("batch",) + shapes[o]) for o in order]
    return fx._write(directory, "wide_windows.onnx", nodes, [("x", "f32", ("batch", 2, 7, 8))], outs, inits,
                     lambda b: {o: (b,) + shapes[o] for o in order}, opset=19)


def _masked_tail(fx, directory):
    """lane onnx-ops-3: x [batch, 6] ->
    y   TorchXRayVision's op_norm tail as torch exports it: thresholds thr [6] (one NaN) expanded to x's shape,
        A = (sigmoid(x) < thr) & ~isnan(thr), A1 = ~(sigmoid(x) < thr) & ~isnan(thr); the masked fill
        Where(Cast(A), Reshape(S[A] / (thr[A] * 2), []), base) and the masked scatter
        ScatterND(that, Transpose(NonZero(Expand(A1, Shape(that)))), Slice(Reshape(1 - (1 - S[A1]) /
        ((1 - thr[A1]) * 2), [-1]), 0, the index count)), every GatherND over Transpose(NonZero(mask))  [batch, 6]
    y2  x[:, 0:4] * Range(0.5 (a Constant node), 3.0, 0.75) (a float Range: 0.5, 1.25, 2.0, 2.75)           [batch, 4]
    y3  x + Bernoulli(kept * 0.0) (probabilities statically zero)                                            [batch, 6]
    y4  Einsum("bi,bj->ij", x, x) (x's Gram matrix: one matmul over the batch)                               [6, 6]
    y5  Einsum("ii->i", y4) (its diagonal: one gather)                                                         [6]"""
    nan = float("nan")
    inits = [fx.tensor("thr", "f32", (6,), (0.3, nan, 0.6, 0.45, 0.7, 0.55)),
             fx.tensor("base", "f32", (1, 6), (0.25,) * 6),
             fx.tensor("two", "f32", (), (2.0,)), fx.tensor("one", "f32", (), (1.0,)),
             fx.tensor("flat", "i64", (1,), (-1,)), fx.tensor("scalar", "i64", (0,), ()),
             fx.tensor("zero1", "i64", (1,), (0,)), fx.tensor("zero_s", "i64", (), (0,)),
             fx.tensor("ax0", "i64", (1,), (0,)), fx.tensor("ax1", "i64", (1,), (1,)),
             fx.tensor("four", "i64", (1,), (4,)),
             fx.tensor("limit", "f32", (), (3.0,)), fx.tensor("delta", "f32", (), (0.75,)),
             fx.tensor("kept", "f32", (6,), (1.0, 1.0, 0.0, 1.0, 1.0, 1.0)), fx.tensor("zero_f", "f32", (), (0.0,))]
    perm = dict(perm=(1, 0))
    nodes = [fx.node("Shape", ["x"], ["shp"], name="shape_x"),
             fx.node("Expand", ["thr", "shp"], ["E"], name="expand_thr"),
             fx.node("Sigmoid", ["x"], ["S"], name="sigmoid"),
             fx.node("Less", ["S", "E"], ["L"], name="less"),
             fx.node("IsNaN", ["E"], ["isn"], name="isnan"),
             fx.node("Not", ["isn"], ["nn"], name="not_nan"),
             fx.node("And", ["L", "nn"], ["A"], name="and_a"),
             fx.node("Not", ["L"], ["nl"], name="not_less"),
             fx.node("And", ["nl", "nn"], ["A1"], name="and_a1"),
             fx.node("NonZero", ["A"], ["nz0"], name="nz0"), fx.node("Transpose", ["nz0"], ["t0"], name="t0", **perm),
             fx.node("GatherND", ["S", "t0"], ["g0"], name="g0"),
             fx.node("NonZero", ["A"], ["nz1"], name="nz1"), fx.node("Transpose", ["nz1"], ["t1"], name="t1", **perm),
             fx.node("GatherND", ["E", "t1"], ["g1"], name="g1"),
             fx.node("Mul", ["g1", "two"], ["m1"], name="m1"), fx.node("Div", ["g0", "m1"], ["d0"], name="d0"),
             fx.node("Reshape", ["d0", "scalar"], ["r1"], name="r1"),
             fx.node("NonZero", ["A1"], ["nz2"], name="nz2"), fx.node("Transpose", ["nz2"], ["t2"], name="t2", **perm),
             fx.node("GatherND", ["S", "t2"], ["g2"], name="g2"), fx.node("Sub", ["one", "g2"], ["s0"], name="s0"),
             fx.node("NonZero", ["A1"], ["nz3"], name="nz3"), fx.node("Transpose", ["nz3"], ["t3"], name="t3", **perm),
             fx.node("GatherND", ["E", "t3"], ["g3"], name="g3"), fx.node("Sub", ["one", "g3"], ["s1"], name="s1"),
             fx.node("Mul", ["s1", "two"], ["m2"], name="m2"), fx.node("Div", ["s0", "m2"], ["d1"], name="d1"),
             fx.node("Sub", ["one", "d1"], ["s2"], name="s2"),
             fx.node("Cast", ["A"], ["cA"], name="cast_a", to=9),
             fx.node("Where", ["cA", "r1", "base"], ["w1"], name="masked_fill"),
             fx.node("Shape", ["w1"], ["shw"], name="shape_w1"),
             fx.node("Expand", ["A1", "shw"], ["ex1"], name="expand_a1"),
             fx.node("NonZero", ["ex1"], ["nz4"], name="nz4"), fx.node("Transpose", ["nz4"], ["t4"], name="t4", **perm),
             fx.node("Reshape", ["s2", "flat"], ["r2"], name="r2"),
             fx.node("Shape", ["t4"], ["sh4"], name="shape_t4"),
             fx.node("Gather", ["sh4", "zero_s"], ["gq"], name="count", axis=0),
             fx.node("Unsqueeze", ["gq", "ax0"], ["uq"], name="count_1d"),
             fx.node("Slice", ["r2", "zero1", "uq", "ax0"], ["sl"], name="values"),
             fx.node("ScatterND", ["w1", "t4", "sl"], ["y"], name="masked_scatter"),
             fx.node("Constant", [], ["start"], name="start", value=fx.tensor("start_v", "f32", (), (0.5,))),
             fx.node("Range", ["start", "limit", "delta"], ["rg"], name="range_f"),
             fx.node("Slice", ["x", "zero1", "four", "ax1"], ["xs"], name="first4"),
             fx.node("Mul", ["xs", "rg"], ["y2"], name="scaled"),
             fx.node("Mul", ["kept", "zero_f"], ["p0"], name="prob"),
             fx.node("Bernoulli", ["p0"], ["bm"], name="sample"),
             fx.node("Add", ["x", "bm"], ["y3"], name="plus_sample"),
             fx.node("Einsum", ["x", "x"], ["y4"], name="gram", equation="bi,bj->ij"),
             fx.node("Einsum", ["y4"], ["y5"], name="diagonal", equation="ii->i")]
    shapes = {"y": ("batch", 6), "y2": ("batch", 4), "y3": ("batch", 6), "y4": (6, 6), "y5": (6,)}
    order = ("y", "y2", "y3", "y4", "y5")
    outs = [(o, "f32", shapes[o]) for o in order]
    return fx._write(directory, "masked_tail.onnx", nodes, [("x", "f32", ("batch", 6))], outs, inits,
                     lambda b: {o: tuple(b if d == "batch" else d for d in shapes[o]) for o in order}, opset=17)


def _resize_ct3(fx, directory):
    """lane onnx-ops-3: x [3, 2, 3, 4, 4] (the batch fixed: Resize's sizes name it) ->
    t3  ConvTranspose 3-D weight [2, 3, 2, 3, 3], bias, strides (1, 2, 2), pads (0, 1, 1, 0, 1, 1),
        output_padding (0, 1, 0)                                                                 [3, 3, 4, 8, 7]
    r3  Resize linear half_pixel, scales (1, 1, 2, 2, 2) (trilinear)                             [3, 2, 6, 8, 8]
    r2n Resize nearest asymmetric floor of x viewed (3, 6, 4, 4), sizes (3, 6, 8, 6)            [3, 6, 8, 6]
    r2l Resize linear align_corners of the same view, scales (1, 1, 1.5, 2.0)                   [3, 6, 6, 8]"""
    inits = [fx.weight("w3", (2, 3, 2, 3, 3), 81), fx.weight("b3", (3,), 82),
             fx.tensor("sc3", "f32", (5,), (1.0, 1.0, 2.0, 2.0, 2.0)),
             fx.tensor("v4", "i64", (4,), (3, 6, 4, 4)),
             fx.tensor("sz2", "i64", (4,), (3, 6, 8, 6)),
             fx.tensor("sc2", "f32", (4,), (1.0, 1.0, 1.5, 2.0))]
    nodes = [fx.node("ConvTranspose", ["x", "w3", "b3"], ["t3"], name="convt3", kernel_shape=(2, 3, 3),
                     strides=(1, 2, 2), pads=(0, 1, 1, 0, 1, 1), output_padding=(0, 1, 0)),
             fx.node("Resize", ["x", "", "sc3"], ["r3"], name="trilinear", mode="linear",
                     coordinate_transformation_mode="half_pixel"),
             fx.node("Reshape", ["x", "v4"], ["x4"], name="view4"),
             fx.node("Resize", ["x4", "", "", "sz2"], ["r2n"], name="nearest", mode="nearest",
                     coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
             fx.node("Resize", ["x4", "", "sc2"], ["r2l"], name="bilinear", mode="linear",
                     coordinate_transformation_mode="align_corners")]
    shapes = {"t3": (3, 3, 4, 8, 7), "r3": (3, 2, 6, 8, 8), "r2n": (3, 6, 8, 6), "r2l": (3, 6, 6, 8)}
    order = ("t3", "r3", "r2n", "r2l")
    outs = [(o, "f32", shapes[o]) for o in order]
    return fx._write(directory, "resize_ct3.onnx", nodes, [("x", "f32", (3, 2, 3, 4, 4))], outs, inits,
                     lambda b: {o: shapes[o] for o in order}, opset=19)


# model name -> (builder, initializers the eager reference reads)
MODELS = {
    "mixed": (lambda fx, d: _mixed(fx, d), ("bias",)),
    "grouped_conv": (lambda fx, d: _grouped_conv(fx, d), ("gw", "gb", "dw")),
    "padded_pools": (lambda fx, d: _padded_pools(fx, d), ()),
    "embedding_linear": (lambda fx, d: fx.write_fixture("embedding_linear", d), ("table", "proj", "proj_b")),
    "batchnorm_relu": (lambda fx, d: fx.write_fixture("batchnorm_relu", d),
                       ("bn_scale", "bn_bias", "bn_mean", "bn_var")),
    "linear_ln_linear": (lambda fx, d: fx.write_fixture("linear_layernorm_linear", d), ("w1",)),
    "wide_windows": (lambda fx, d: _wide_windows(fx, d), ("cw", "ct", "ctb")),
    "masked_tail": (lambda fx, d: _masked_tail(fx, d), ()),
    "resize_ct3": (lambda fx, d: _resize_ct3(fx, d), ("w3", "b3")),
}


def _write_one(model):
    fx = _fx()
    build, wanted = MODELS[model]
    f = build(fx, str(OUT))
    written = [os.path.basename(f.path)]
    for name in wanted:
        t = f.initializers[name]
        assert t.dtype == "f32" and t.external is None, (model, name)
        out = OUT / f"{model}-{name}.f32"
        out.write_bytes(t.data)
        written.append(out.name)
    return written


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(len(MODELS), os.cpu_count() or 1)) as pool:
        for files in pool.map(_write_one, sorted(MODELS)):
            print(" ".join(files))


if __name__ == "__main__":
    main()
