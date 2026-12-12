# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""import_model over the old fixture models and operation sweeps (lane checks-a run 4, 2026-12-09; suite module, no
`main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old test: python_capi/tests/test_parity_import_lower.py
on origin/archive/python-tests-disaster-20261209 (from bindings/mojolearn/tests/test_import_lower_native.py), whose
models came from tools/oracle/onnx_fixture.py there; that writer is ported in parity_a_graphs.mojo and every model
file is written by this check into its scratch directory (removed after). import_model is the function by name
(core/schema/functions/nn_import_top.json), `shapes` a TREE dict {input: (dims...)}; ImportedProgram.run is its admit
call (query 2000) with the inputs by name and any rank (parity_a_public.mojo `admit_named`). No oracle: the old test's
was the deleted Python lowering; what is checked is what it held beyond it.

    0  oR107 test_fixture_imports_runs_and_refuses_bad_shapes, for the eight FIXTURES (linear_layernorm_linear,
       conv_relu_maxpool_flatten_gemm, attention_two_head_causal, batchnorm_relu, external_sharded, shape_fold,
       padded_maxpool, embedding_linear): at batch 3 it imports, runs, answers the fixture's output size and a second
       run the same bytes; an open batch axis, a shape of the wrong rank and a shape for a name that is not an input
       are refused
    1  oR108 test_sweeps_import_and_run: the ops sweep (37 outputs), the norms sweep (9) and the constants sweep (3)
       import at batch 3, run, answer that many outputs and the same bytes twice
    2  oR109 test_refusal_sweep_lists_every_check: the refusal model is refused naming the bfloat16 input xb
       ("bfloat16 inputs") and the nodes gelu_bad, pool_rect, pad_reflect, argmax_last, resize; conv_strides,
       slice_steps and cast_int lower (not named)
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from checks.native_tests.parity_a_public import (
    has, expect_words, one_key, one_value, call, NdArg, nd_f32, nd_i64, admit_named, fields_bytes, same_byte_lists,
    adopt_output,
)
from checks.native_tests.parity_a_files import scratch_dir, drop_dir
from checks.native_tests.parity_a_graphs import (
    OnnxTensor, t_f32, t_i64, t_f16, t_f64, t_bf16, fx_values, fx_weight, value_info, value_info_open, node, no_attrs,
    attrs1, attrs2, attrs3, a_int, a_float, a_str, a_ints, a_tensor, write_model, ONNX_F32, ONNX_I64, ONNX_BOOL,
    ONNX_BF16,
)
from checks.native_tests.parity_a_public import pseudo
from mojo_api.member import Member, NamedOutputs, TreeValue, named_text
from mojo_api.functions import FunctionArray
from mojo_api.values import SchemaValue
from mojo_api.capi_extern import MEMBER_OP_PREDICT

comptime PARITY_IMPORT_CASES = 3
comptime BATCH = 3


def _l(*items: Int) -> List[Int]:
    var out = List[Int]()
    for v in items:  # small-loop(a shape)
        out.append(v)
    return out^


def _s(*items: String) -> List[String]:
    var out = List[String]()
    for v in items:  # small-loop(a node's names)
        out.append(String(v))
    return out^


struct ImportedModel(Movable):
    """A written model: its path, its one input's name, dtype (ONNX code) and batch-3 shape, and the size of each output
    at batch 3 (0: not stated)."""

    var path: String
    var input: String
    var dtype: Int
    var shape: List[Int]
    var sizes: List[Int]

    def __init__(out self, var path: String, var input: String, dtype: Int, var shape: List[Int], var sizes: List[Int]):
        self.path = path^
        self.input = input^
        self.dtype = dtype
        self.shape = shape^
        self.sizes = sizes^


def _shapes_value(name: String, shape: List[Int], extra: Bool) -> SchemaValue:
    """shapes={name: shape} (and "not_an_input": (1,) when `extra`) as one TREE dict."""
    var t = TreeValue()
    t.dict(2 if extra else 1)
    t.text_value(name)
    t.tuple(len(shape))
    for i in range(len(shape)):  # small-loop(a rank)
        t.integer(shape[i])
    if extra:
        t.text_value(String("not_an_input"))
        t.tuple(1)
        t.integer(1)
    return t.value()


def _import(path: String, name: String, shape: List[Int], with_shapes: Bool, extra: Bool) raises -> Member:
    var keys = one_key(String("source"))
    var values = List[SchemaValue]()
    values.append(named_text(path))
    if with_shapes:
        keys.append(String("shapes"))
        values.append(_shapes_value(name, shape, extra))
    var out = call(String("import_model"), keys, values, List[String](), List[FunctionArray]())
    return adopt_output(out, String("program"))  # (a STATE output [family, handle], owned by the Member)


def _import_refusal(path: String, name: String, shape: List[Int], with_shapes: Bool, extra: Bool) -> String:
    try:
        var m = _import(path, name, shape, with_shapes, extra)
        _ = m.family()
    except problem:
        return String(problem)
    return String("")


def _run(mut p: Member, m: ImportedModel) raises -> NamedOutputs:
    var n = 1
    for i in range(len(m.shape)):  # small-loop(a rank)
        n *= m.shape[i]
    var args = List[NdArg]()
    var f = pseudo(n, 5)
    var ids = List[Int64](length=n, fill=0)
    for i in range(n):  # small-loop(input values)
        ids[i] = Int64(i % 3)
    if m.dtype == ONNX_I64:
        args.append(nd_i64(ids, m.shape))
    else:
        args.append(nd_f32(f, m.shape))
    var words = List[Int64]()
    var flags: List[Bool] = [False]
    var r = admit_named(p, MEMBER_OP_PREDICT, 2000, List[String](), List[SchemaValue](), args, one_key(m.input), flags,
                        words)
    _ = len(f) + len(ids)
    return r^


def _outputs(r: NamedOutputs) raises -> List[Int]:
    """The element count of each output field (the run's RESULT: one field per output, in order)."""
    var out = List[Int]()
    var names = r.names()
    for k in range(len(names)):  # small-loop(the result's fields)
        out.append(r.count_of(names[k]))
    return out^


def _run_twice(mut p: Member, m: ImportedModel, what: String) raises -> List[Int]:
    var a = _run(p, m)
    var b = _run(p, m)
    require(same_byte_lists(fields_bytes(a), fields_bytes(b)), what + ": a second run gave other bytes")
    return _outputs(a)


# ---- the eight fixtures (tools/oracle/onnx_fixture.py FIXTURES)


def _linear_ln_linear(d: String, external: Bool) raises -> ImportedModel:
    var inits = List[OnnxTensor]()
    inits.append(fx_weight(String("w1"), _l(5, 6), 1, 0.5))
    inits.append(fx_weight(String("b1"), _l(5), 2, 0.5))
    inits.append(fx_weight(String("ln_scale"), _l(5), 3, 0.5))
    inits.append(fx_weight(String("ln_bias"), _l(5), 4, 0.5))
    inits.append(fx_weight(String("w2"), _l(3, 5), 5, 0.5))
    inits.append(fx_weight(String("b2"), _l(3), 6, 0.5))
    if external:
        for i in range(6):  # small-loop(initializers)
            inits[i].external = String("shard0.bin") if i < 2 else String("shard1.bin")
    var nodes = List[List[UInt8]]()
    nodes.append(node(String("Gemm"), _s("x", "w1", "b1"), _s("h"), String("fc1"), attrs1(a_int(String("transB"), 1))))
    nodes.append(node(String("LayerNormalization"), _s("h", "ln_scale", "ln_bias"), _s("hn"), String("ln"),
                      attrs2(a_int(String("axis"), -1), a_float(String("epsilon"), 1e-5))))
    nodes.append(node(String("Gemm"), _s("hn", "w2", "b2"), _s("y"), String("fc2"), attrs1(a_int(String("transB"), 1))))
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(-1, 6)))
    var outs = List[List[UInt8]]()
    outs.append(value_info(String("y"), ONNX_F32, _l(-1, 3)))
    var file = String("linear_ln_linear_ext.onnx") if external else String("linear_ln_linear.onnx")
    return ImportedModel(write_model(d, file, nodes, inits^, ins, outs, 17), String("x"), ONNX_F32, _l(BATCH, 6), _l(BATCH * 3))


def _conv_pool_gemm(d: String) raises -> ImportedModel:
    var inits = List[OnnxTensor]()
    inits.append(fx_weight(String("conv_w"), _l(4, 3, 3, 3), 11, 0.5))
    inits.append(fx_weight(String("conv_b"), _l(4), 12, 0.5))
    inits.append(fx_weight(String("fc_w"), _l(10, 64), 13, 0.1))
    inits.append(fx_weight(String("fc_b"), _l(10), 14, 0.5))
    var nodes = List[List[UInt8]]()
    nodes.append(node(String("Conv"), _s("x", "conv_w", "conv_b"), _s("c"), String("conv"),
                      attrs3(a_ints(String("kernel_shape"), _l(3, 3)), a_ints(String("pads"), _l(1, 1, 1, 1)),
                             a_ints(String("strides"), _l(1, 1)))))
    nodes.append(node(String("Relu"), _s("c"), _s("r"), String("relu"), no_attrs()))
    nodes.append(node(String("MaxPool"), _s("r"), _s("p"), String("pool"),
                      attrs2(a_ints(String("kernel_shape"), _l(2, 2)), a_ints(String("strides"), _l(2, 2)))))
    nodes.append(node(String("Flatten"), _s("p"), _s("f"), String("flatten"), attrs1(a_int(String("axis"), 1))))
    nodes.append(node(String("Gemm"), _s("f", "fc_w", "fc_b"), _s("y"), String("fc"), attrs1(a_int(String("transB"), 1))))
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(-1, 3, 8, 8)))
    var outs = List[List[UInt8]]()
    outs.append(value_info(String("y"), ONNX_F32, _l(-1, 10)))
    return ImportedModel(write_model(d, String("conv_pool_gemm.onnx"), nodes, inits^, ins, outs, 17), String("x"), ONNX_F32,
                 _l(BATCH, 3, 8, 8), _l(BATCH * 10))


def _attention(d: String) raises -> ImportedModel:
    var t = 5
    var dm = 8
    var heads = 2
    var dh = dm // heads
    var mask = List[Float32](length=t * t, fill=0.0)
    for r in range(t):  # small-loop(mask rows)
        for c in range(t):  # small-loop(mask columns)
            if c > r:
                mask[r * t + c] = -1e9
    var inits = List[OnnxTensor]()
    inits.append(fx_weight(String("wq"), _l(dm, dm), 21, 0.5))
    inits.append(fx_weight(String("wk"), _l(dm, dm), 22, 0.5))
    inits.append(fx_weight(String("wv"), _l(dm, dm), 23, 0.5))
    inits.append(fx_weight(String("wo"), _l(dm, dm), 24, 0.5))
    inits.append(t_i64(String("heads_shape"), _l(4), _l(0, 0, heads, dh)))
    inits.append(t_i64(String("merge_shape"), _l(3), _l(0, 0, dm)))
    inits.append(t_f32(String("scale"), List[Int](), [Float32(0.5)]))  # 1 / sqrt(4)
    inits.append(t_f32(String("mask"), _l(1, 1, t, t), mask))
    var nodes = List[List[UInt8]]()
    nodes.append(node(String("MatMul"), _s("x", "wq"), _s("q"), String("q_proj"), no_attrs()))
    nodes.append(node(String("MatMul"), _s("x", "wk"), _s("k"), String("k_proj"), no_attrs()))
    nodes.append(node(String("MatMul"), _s("x", "wv"), _s("v"), String("v_proj"), no_attrs()))
    nodes.append(node(String("Reshape"), _s("q", "heads_shape"), _s("qh"), String("q_heads"), no_attrs()))
    nodes.append(node(String("Reshape"), _s("k", "heads_shape"), _s("kh"), String("k_heads"), no_attrs()))
    nodes.append(node(String("Reshape"), _s("v", "heads_shape"), _s("vh"), String("v_heads"), no_attrs()))
    nodes.append(node(String("Transpose"), _s("qh"), _s("qt"), String("q_t"), attrs1(a_ints(String("perm"), _l(0, 2, 1, 3)))))
    nodes.append(node(String("Transpose"), _s("kh"), _s("kt"), String("k_t"), attrs1(a_ints(String("perm"), _l(0, 2, 3, 1)))))
    nodes.append(node(String("Transpose"), _s("vh"), _s("vt"), String("v_t"), attrs1(a_ints(String("perm"), _l(0, 2, 1, 3)))))
    nodes.append(node(String("MatMul"), _s("qt", "kt"), _s("s"), String("scores"), no_attrs()))
    nodes.append(node(String("Mul"), _s("s", "scale"), _s("ss"), String("scaled"), no_attrs()))
    nodes.append(node(String("Add"), _s("ss", "mask"), _s("sm"), String("masked"), no_attrs()))
    nodes.append(node(String("Softmax"), _s("sm"), _s("p"), String("softmax"), attrs1(a_int(String("axis"), -1))))
    nodes.append(node(String("MatMul"), _s("p", "vt"), _s("o"), String("pv"), no_attrs()))
    nodes.append(node(String("Transpose"), _s("o"), _s("ot"), String("o_t"), attrs1(a_ints(String("perm"), _l(0, 2, 1, 3)))))
    nodes.append(node(String("Reshape"), _s("ot", "merge_shape"), _s("om"), String("merge"), no_attrs()))
    nodes.append(node(String("MatMul"), _s("om", "wo"), _s("y"), String("o_proj"), no_attrs()))
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(-1, t, dm)))
    var outs = List[List[UInt8]]()
    outs.append(value_info(String("y"), ONNX_F32, _l(-1, t, dm)))
    return ImportedModel(write_model(d, String("attention_causal.onnx"), nodes, inits^, ins, outs, 17), String("x"), ONNX_F32,
                 _l(BATCH, t, dm), _l(BATCH * t * dm))


def _batchnorm_relu(d: String) raises -> ImportedModel:
    var var_values = fx_values(4, 34, 1.0)
    for i in range(4):  # small-loop(channels)
        var_values[i] = abs(var_values[i]) + Float32(0.5)
    var inits = List[OnnxTensor]()
    inits.append(fx_weight(String("bn_scale"), _l(4), 31, 0.5))
    inits.append(fx_weight(String("bn_bias"), _l(4), 32, 0.5))
    inits.append(fx_weight(String("bn_mean"), _l(4), 33, 0.5))
    inits.append(t_f32(String("bn_var"), _l(4), var_values))
    var nodes = List[List[UInt8]]()
    nodes.append(node(String("BatchNormalization"), _s("x", "bn_scale", "bn_bias", "bn_mean", "bn_var"), _s("n"),
                      String("bn"), attrs1(a_float(String("epsilon"), 1e-5))))
    nodes.append(node(String("Relu"), _s("n"), _s("y"), String("relu"), no_attrs()))
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(-1, 4, 5, 5)))
    var outs = List[List[UInt8]]()
    outs.append(value_info(String("y"), ONNX_F32, _l(-1, 4, 5, 5)))
    return ImportedModel(write_model(d, String("batchnorm_relu.onnx"), nodes, inits^, ins, outs, 17), String("x"), ONNX_F32,
                 _l(BATCH, 4, 5, 5), _l(BATCH * 100))


def _shape_fold(d: String) raises -> ImportedModel:
    var inits = List[OnnxTensor]()
    inits.append(t_i64(String("zero"), List[Int](), _l(0)))
    var minus = t_i64(String("minus_one"), _l(1), _l(-1))
    minus.typed = True
    inits.append(minus^)
    var nodes = List[List[UInt8]]()
    nodes.append(node(String("Shape"), _s("x"), _s("s"), String("shape"), no_attrs()))
    nodes.append(node(String("Gather"), _s("s", "zero"), _s("b"), String("batch_dim"), attrs1(a_int(String("axis"), 0))))
    nodes.append(node(String("Constant"), List[String](), _s("axes0"), String("axes_const"),
                      attrs1(a_ints(String("value_ints"), _l(0)))))
    nodes.append(node(String("Unsqueeze"), _s("b", "axes0"), _s("bu"), String("unsq"), no_attrs()))
    nodes.append(node(String("Concat"), _s("bu", "minus_one"), _s("target"), String("target"),
                      attrs1(a_int(String("axis"), 0))))
    nodes.append(node(String("Reshape"), _s("x", "target"), _s("r"), String("reshape"), no_attrs()))
    nodes.append(node(String("Relu"), _s("r"), _s("y"), String("relu"), no_attrs()))
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(-1, 2, 3)))
    var outs = List[List[UInt8]]()
    outs.append(value_info(String("y"), ONNX_F32, _l(-1, 6)))
    return ImportedModel(write_model(d, String("shape_fold.onnx"), nodes, inits^, ins, outs, 17), String("x"), ONNX_F32,
                 _l(BATCH, 2, 3), _l(BATCH * 6))


def _padded_maxpool(d: String) raises -> ImportedModel:
    var nodes = List[List[UInt8]]()
    nodes.append(node(String("MaxPool"), _s("x"), _s("p"), String("pool"),
                      attrs3(a_ints(String("kernel_shape"), _l(3, 3)), a_ints(String("strides"), _l(2, 2)),
                             a_ints(String("pads"), _l(1, 1, 1, 1)))))
    nodes.append(node(String("Relu"), _s("p"), _s("y"), String("relu"), no_attrs()))
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(-1, 3, 7, 7)))
    var outs = List[List[UInt8]]()
    outs.append(value_info(String("y"), ONNX_F32, _l(-1, 3, 4, 4)))
    return ImportedModel(write_model(d, String("padded_maxpool.onnx"), nodes, List[OnnxTensor](), ins, outs, 17), String("x"),
                 ONNX_F32, _l(BATCH, 3, 7, 7), _l(BATCH * 48))


def _embedding_linear(d: String) raises -> ImportedModel:
    var inits = List[OnnxTensor]()
    inits.append(fx_weight(String("table"), _l(11, 6), 61, 0.5))
    inits.append(fx_weight(String("proj"), _l(6, 3), 62, 0.5))
    inits.append(fx_weight(String("proj_b"), _l(3), 63, 0.5))
    var nodes = List[List[UInt8]]()
    nodes.append(node(String("Gather"), _s("table", "ids"), _s("e"), String("embed"), attrs1(a_int(String("axis"), 0))))
    nodes.append(node(String("MatMul"), _s("e", "proj"), _s("m"), String("proj"), no_attrs()))
    nodes.append(node(String("Add"), _s("m", "proj_b"), _s("y"), String("proj_bias"), no_attrs()))
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("ids"), ONNX_I64, _l(-1, 4)))
    var outs = List[List[UInt8]]()
    outs.append(value_info(String("y"), ONNX_F32, _l(-1, 4, 3)))
    return ImportedModel(write_model(d, String("embedding_linear.onnx"), nodes, inits^, ins, outs, 17), String("ids"), ONNX_I64,
                 _l(BATCH, 4), _l(BATCH * 12))


def _fixture(which: Int, d: String) raises -> ImportedModel:
    if which == 0:
        return _linear_ln_linear(d, False)
    elif which == 1:
        return _conv_pool_gemm(d)
    elif which == 2:
        return _attention(d)
    elif which == 3:
        return _batchnorm_relu(d)
    elif which == 4:
        return _linear_ln_linear(d, True)
    elif which == 5:
        return _shape_fold(d)
    elif which == 6:
        return _padded_maxpool(d)
    return _embedding_linear(d)


def _fixtures(d: String) raises:
    for which in range(8):  # small-loop(the eight fixtures)
        var m = _fixture(which, d)
        var what = String("fixture ") + String(which)
        var p = _import(m.path, m.input, m.shape, True, False)
        var sizes = _run_twice(p, m, what)
        require(len(sizes) == len(m.sizes), what + ": " + String(len(sizes)) + " outputs")
        for i in range(len(sizes)):  # small-loop(outputs)
            require(sizes[i] == m.sizes[i], what + ": output " + String(i) + " holds " + String(sizes[i]) + " values, not "
                    + String(m.sizes[i]))
        require(_import_refusal(m.path, m.input, m.shape, False, False).byte_length() > 0,
                what + ": an open batch axis was admitted")
        require(_import_refusal(m.path, m.input, _l(2), True, False).byte_length() > 0,
                what + ": a shape of the wrong rank was admitted")
        require(_import_refusal(m.path, m.input, m.shape, True, True).byte_length() > 0,
                what + ": a shape for a name that is not an input was admitted")


# ---- the three sweeps


def _n(op: String, ins: List[String], outs: List[String], name: String, var attrs: List[List[UInt8]]) -> List[UInt8]:
    return node(op, ins, outs, name, attrs^)


def _ops_sweep(d: String, mut count: Int) raises -> ImportedModel:
    var inits = List[OnnxTensor]()
    inits.append(fx_weight(String("gw"), _l(4, 6), 71, 0.5))
    inits.append(fx_weight(String("gb"), _l(4), 72, 0.5))
    inits.append(fx_weight(String("gw2"), _l(6, 4), 73, 0.5))
    inits.append(fx_weight(String("gb2"), _l(1, 4), 74, 0.5))
    inits.append(t_i64(String("two"), List[Int](), _l(2)))
    inits.append(t_f32(String("zero"), List[Int](), [Float32(0.0)]))
    inits.append(t_f32(String("lo"), List[Int](), [Float32(-0.25)]))
    inits.append(t_i64(String("split"), _l(2), _l(2, 4)))
    inits.append(t_i64(String("rs_axes"), _l(1), _l(1)))
    inits.append(t_i64(String("unsq"), _l(1), _l(0)))
    inits.append(t_i64(String("exp_shape"), _l(3), _l(2, BATCH, 6)))
    inits.append(fx_weight(String("pw"), _l(1, 6), 75, 0.25))
    var nodes = List[List[UInt8]]()
    nodes.append(_n(String("Gemm"), _s("x", "gw", "gb"), _s("g1"), String("gemm_tb"),
                    attrs3(a_int(String("transB"), 1), a_float(String("alpha"), 0.5), a_float(String("beta"), 2.0))))
    nodes.append(_n(String("Gemm"), _s("x", "gw2", "gb2"), _s("g2"), String("gemm_alpha"),
                    attrs1(a_float(String("alpha"), 1.5))))
    nodes.append(_n(String("Neg"), _s("x"), _s("neg"), String("neg"), no_attrs()))
    nodes.append(_n(String("LeakyRelu"), _s("x"), _s("lrelu"), String("lrelu"), attrs1(a_float(String("alpha"), 0.1))))
    nodes.append(_n(String("Elu"), _s("x"), _s("elu"), String("elu"), no_attrs()))
    nodes.append(_n(String("HardSigmoid"), _s("x"), _s("hsig"), String("hsig"), no_attrs()))
    nodes.append(_n(String("Gelu"), _s("x"), _s("gelu"), String("gelu"), attrs1(a_str(String("approximate"), String("tanh")))))
    nodes.append(_n(String("Erf"), _s("x"), _s("erf"), String("erf"), no_attrs()))
    nodes.append(_n(String("Abs"), _s("x"), _s("ab"), String("abs"), no_attrs()))
    nodes.append(_n(String("Sqrt"), _s("ab"), _s("sq"), String("sqrt"), no_attrs()))
    nodes.append(_n(String("Exp"), _s("x"), _s("ex"), String("exp"), no_attrs()))
    nodes.append(_n(String("Log"), _s("ex"), _s("lg"), String("log"), no_attrs()))
    nodes.append(_n(String("Reciprocal"), _s("ex"), _s("rc"), String("recip"), no_attrs()))
    nodes.append(_n(String("Floor"), _s("x"), _s("fl"), String("floor"), no_attrs()))
    nodes.append(_n(String("Ceil"), _s("x"), _s("ce"), String("ceil"), no_attrs()))
    nodes.append(_n(String("Round"), _s("x"), _s("ro"), String("round"), no_attrs()))
    nodes.append(_n(String("Sin"), _s("x"), _s("si"), String("sin"), no_attrs()))
    nodes.append(_n(String("Cos"), _s("x"), _s("co"), String("cos"), no_attrs()))
    nodes.append(_n(String("Sign"), _s("x"), _s("sg"), String("sign"), no_attrs()))
    nodes.append(_n(String("HardSwish"), _s("x"), _s("hsw"), String("hswish"), no_attrs()))
    nodes.append(_n(String("Softplus"), _s("x"), _s("spl"), String("softplus"), no_attrs()))
    nodes.append(_n(String("Sigmoid"), _s("x"), _s("sgm"), String("sigmoid"), no_attrs()))
    nodes.append(_n(String("Tanh"), _s("x"), _s("th"), String("tanh"), no_attrs()))
    nodes.append(_n(String("Max"), _s("x", "neg", "zero"), _s("mx"), String("max3"), no_attrs()))
    nodes.append(_n(String("Min"), _s("x", "neg"), _s("mn"), String("min2"), no_attrs()))
    nodes.append(_n(String("Greater"), _s("x", "zero"), _s("gt"), String("gt"), no_attrs()))
    nodes.append(_n(String("Less"), _s("x", "lo"), _s("lt"), String("lt"), no_attrs()))
    nodes.append(_n(String("GreaterOrEqual"), _s("x", "pw"), _s("ge"), String("ge"), no_attrs()))
    nodes.append(_n(String("LessOrEqual"), _s("x", "pw"), _s("le"), String("le"), no_attrs()))
    nodes.append(_n(String("Equal"), _s("fl", "ce"), _s("eq"), String("eq"), no_attrs()))
    nodes.append(_n(String("And"), _s("gt", "ge"), _s("an"), String("and"), no_attrs()))
    nodes.append(_n(String("Or"), _s("lt", "le"), _s("orr"), String("or"), no_attrs()))
    nodes.append(_n(String("Not"), _s("an"), _s("nt"), String("not"), no_attrs()))
    nodes.append(_n(String("Where"), _s("gt", "x", "neg"), _s("wh"), String("where"), no_attrs()))
    nodes.append(_n(String("Pow"), _s("x", "two"), _s("p2"), String("pow_int"), no_attrs()))
    nodes.append(_n(String("Pow"), _s("ab", "pw"), _s("pt"), String("pow_tensor"), no_attrs()))
    nodes.append(_n(String("Clip"), _s("x", "lo"), _s("cl"), String("clip_lo"), no_attrs()))
    nodes.append(_n(String("ReduceSum"), _s("x", "rs_axes"), _s("rsum"), String("rsum"), attrs1(a_int(String("keepdims"), 1))))
    nodes.append(_n(String("ReduceMax"), _s("x"), _s("rmax"), String("rmax"),
                    attrs2(a_ints(String("axes"), _l(1)), a_int(String("keepdims"), 0))))
    nodes.append(_n(String("ReduceMin"), _s("x", "rs_axes"), _s("rmin"), String("rmin"), attrs1(a_int(String("keepdims"), 0))))
    nodes.append(_n(String("ReduceL2"), _s("x"), _s("rl2"), String("rl2"), attrs1(a_int(String("keepdims"), 1))))
    nodes.append(_n(String("ReduceMean"), _s("x"), _s("rmean"), String("rmean"), attrs1(a_int(String("keepdims"), 0))))
    nodes.append(_n(String("Softmax"), _s("x"), _s("sm0"), String("softmax_0"), attrs1(a_int(String("axis"), 0))))
    nodes.append(_n(String("LogSoftmax"), _s("x"), _s("lsm"), String("log_softmax"), no_attrs()))
    nodes.append(_n(String("Split"), _s("x", "split"), _s("s_a", "s_b"), String("split"), attrs1(a_int(String("axis"), 1))))
    nodes.append(_n(String("Concat"), _s("s_b", "s_a", "s_a"), _s("cat"), String("concat"), attrs1(a_int(String("axis"), -1))))
    nodes.append(_n(String("Transpose"), _s("cat"), _s("tr"), String("transpose"), no_attrs()))
    nodes.append(_n(String("Unsqueeze"), _s("x", "unsq"), _s("ux"), String("unsqueeze"), no_attrs()))
    nodes.append(_n(String("Expand"), _s("ux", "exp_shape"), _s("xp"), String("expand"), no_attrs()))
    nodes.append(_n(String("ArgMax"), _s("x"), _s("am"), String("argmax"),
                    attrs2(a_int(String("axis"), 1), a_int(String("keepdims"), 1))))
    nodes.append(_n(String("Identity"), _s("sq"), _s("idn"), String("identity"), no_attrs()))
    var names: List[String] = ["g1", "g2", "lrelu", "elu", "hsig", "gelu", "erf", "lg", "rc", "ro", "si", "co", "sg",
                               "hsw", "spl", "sgm", "th", "mx", "mn", "eq", "orr", "nt", "wh", "p2", "pt", "cl", "rsum",
                               "rmax", "rmin", "rl2", "rmean", "sm0", "lsm", "tr", "xp", "am", "idn"]
    var outs = List[List[UInt8]]()
    for i in range(len(names)):  # small-loop(the sweep's outputs)
        outs.append(value_info_open(names[i], ONNX_I64 if names[i] == "am" else ONNX_F32))
    count = len(names)
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(-1, 6)))
    return ImportedModel(write_model(d, String("ops_sweep.onnx"), nodes, inits^, ins, outs, 20), String("x"), ONNX_F32,
                 _l(BATCH, 6), List[Int]())


def _norms_sweep(d: String, mut count: Int) raises -> ImportedModel:
    var inits = List[OnnxTensor]()
    inits.append(fx_weight(String("in_s"), _l(4), 81, 0.5))
    inits.append(fx_weight(String("in_b"), _l(4), 82, 0.5))
    inits.append(fx_weight(String("gn_s"), _l(4), 83, 0.5))
    inits.append(fx_weight(String("gn_b"), _l(4), 84, 0.5))
    inits.append(fx_weight(String("gg_s"), _l(2), 85, 0.5))
    inits.append(fx_weight(String("gg_b"), _l(2), 86, 0.5))
    inits.append(fx_weight(String("rms_s"), _l(6), 87, 0.5))
    inits.append(fx_weight(String("cw"), _l(6, 2, 3), 88, 0.5))
    inits.append(fx_weight(String("cb"), _l(6), 89, 0.5))
    inits.append(t_i64(String("img"), _l(4), _l(0, 2, 2, 6)))
    var nodes = List[List[UInt8]]()
    nodes.append(_n(String("InstanceNormalization"), _s("x", "in_s", "in_b"), _s("inn"), String("inorm"),
                    attrs1(a_float(String("epsilon"), 1e-4))))
    nodes.append(_n(String("GroupNormalization"), _s("x", "gn_s", "gn_b"), _s("gnn"), String("gnorm_c"),
                    attrs1(a_int(String("num_groups"), 2))))
    nodes.append(_n(String("GroupNormalization"), _s("x", "gg_s", "gg_b"), _s("ggn"), String("gnorm_g"),
                    attrs1(a_int(String("num_groups"), 2))))
    nodes.append(_n(String("RMSNormalization"), _s("x", "rms_s"), _s("rms"), String("rms"), attrs1(a_int(String("axis"), -1))))
    nodes.append(_n(String("Conv"), _s("x", "cw", "cb"), _s("c1"), String("conv1d"),
                    attrs3(a_ints(String("kernel_shape"), _l(3)), a_ints(String("pads"), _l(1, 1)), a_int(String("group"), 2))))
    nodes.append(_n(String("Reshape"), _s("x", "img"), _s("x4"), String("as_image"), no_attrs()))
    nodes.append(_n(String("AveragePool"), _s("x4"), _s("ap"), String("avgpool"),
                    attrs2(a_ints(String("kernel_shape"), _l(2, 2)), a_ints(String("strides"), _l(2, 2)))))
    nodes.append(_n(String("GlobalAveragePool"), _s("x4"), _s("gap"), String("gap"), no_attrs()))
    nodes.append(_n(String("GlobalMaxPool"), _s("x4"), _s("gmp"), String("gmp"), no_attrs()))
    nodes.append(_n(String("MaxPool"), _s("x4"), _s("mp"), String("maxpool_same"),
                    attrs3(a_ints(String("kernel_shape"), _l(2, 2)), a_ints(String("strides"), _l(2, 2)),
                           a_str(String("auto_pad"), String("SAME_UPPER")))))
    var names: List[String] = ["inn", "gnn", "ggn", "rms", "c1", "ap", "gap", "gmp", "mp"]
    var outs = List[List[UInt8]]()
    for i in range(len(names)):  # small-loop(the sweep's outputs)
        outs.append(value_info_open(names[i], ONNX_F32))
    count = len(names)
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(-1, 4, 6)))
    return ImportedModel(write_model(d, String("norms_sweep.onnx"), nodes, inits^, ins, outs, 23), String("x"), ONNX_F32,
                 _l(BATCH, 4, 6), List[Int]())


def _consts_sweep(d: String, mut count: Int) raises -> ImportedModel:
    var b16: List[Float32] = [1.0, -0.5, 0.25, 2.0, -1.0]
    var h16: List[Float32] = [0.5, -1.0, 2.0, 0.25, 1.5]
    var d64: List[Float64] = [0.1, 0.2, 0.3, 0.4, 0.5]
    var inits = List[OnnxTensor]()
    inits.append(fx_weight(String("table"), _l(4, 5), 91, 0.5))
    inits.append(t_i64(String("rows"), _l(3), _l(2, 0, -1)))
    inits.append(t_i64(String("cs_shape"), _l(2), _l(1, 5)))
    inits.append(t_i64(String("k1"), List[Int](), _l(1)))
    inits.append(t_i64(String("pads"), _l(6), _l(0, 1, 0, 0, 0, 2)))
    inits.append(t_f32(String("fill"), List[Int](), [Float32(0.75)]))
    inits.append(t_f16(String("h16"), _l(5), h16))
    inits.append(t_f64(String("d64"), _l(5), d64))
    inits.append(t_bf16(String("b16"), _l(5), b16))
    inits.append(t_bf16(String("wb16"), _l(3, 5), fx_values(15, 92, 0.5)))
    inits.append(t_i64(String("flat"), _l(2), _l(-1, 5)))
    var nodes = List[List[UInt8]]()
    nodes.append(_n(String("Gather"), _s("table", "rows"), _s("picked"), String("const_gather"), attrs1(a_int(String("axis"), 0))))
    nodes.append(_n(String("ReduceSum"), _s("picked"), _s("psum"), String("const_sum"),
                    attrs2(a_ints(String("axes"), _l(0)), a_int(String("keepdims"), 1))))
    nodes.append(_n(String("ConstantOfShape"), _s("cs_shape"), _s("cs"), String("cos_value"),
                    attrs1(a_tensor(String("value"), t_f32(String("v"), _l(1), [Float32(0.125)])))))
    nodes.append(_n(String("Add"), _s("x", "psum"), _s("a1"), String("add_folded"), no_attrs()))
    nodes.append(_n(String("Add"), _s("a1", "cs"), _s("a2"), String("add_cos"), no_attrs()))
    nodes.append(_n(String("Trilu"), _s("a2", "k1"), _s("tu"), String("triu"), attrs1(a_int(String("upper"), 1))))
    nodes.append(_n(String("Trilu"), _s("a2"), _s("tl"), String("tril"), attrs1(a_int(String("upper"), 0))))
    nodes.append(_n(String("Pad"), _s("tu", "pads", "fill"), _s("pd"), String("pad_fill"), no_attrs()))
    nodes.append(_n(String("Mul"), _s("x", "h16"), _s("m16"), String("mul_f16"), no_attrs()))
    nodes.append(_n(String("Mul"), _s("m16", "d64"), _s("m64"), String("mul_f64"), no_attrs()))
    nodes.append(_n(String("Add"), _s("m64", "b16"), _s("mb"), String("add_bf16"), no_attrs()))
    nodes.append(_n(String("Reshape"), _s("mb", "flat"), _s("mf"), String("flat"), no_attrs()))
    nodes.append(_n(String("Gemm"), _s("mf", "wb16"), _s("gy"), String("gemm_bf16"), attrs1(a_int(String("transB"), 1))))
    var names: List[String] = ["tl", "pd", "gy"]
    var outs = List[List[UInt8]]()
    for i in range(len(names)):  # small-loop(the sweep's outputs)
        outs.append(value_info_open(names[i], ONNX_F32))
    count = len(names)
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(-1, 5, 5)))
    return ImportedModel(write_model(d, String("consts_sweep.onnx"), nodes, inits^, ins, outs, 17), String("x"), ONNX_F32,
                 _l(BATCH, 5, 5), List[Int]())


def _sweeps(d: String) raises:
    for which in range(3):  # small-loop(the three sweeps)
        var count = 0
        var m: ImportedModel
        if which == 0:
            m = _ops_sweep(d, count)
        elif which == 1:
            m = _norms_sweep(d, count)
        else:
            m = _consts_sweep(d, count)
        var p = _import(m.path, m.input, m.shape, True, False)
        var sizes = _run_twice(p, m, String("sweep ") + String(which))
        require(len(sizes) == count, "sweep " + String(which) + ": " + String(len(sizes)) + " outputs, not "
                + String(count))


# ---- the refusal sweep


def _refusal_sweep(d: String) raises:
    var inits = List[OnnxTensor]()
    inits.append(fx_weight(String("w"), _l(4, 4, 3, 3), 101, 0.5))
    inits.append(fx_weight(String("ln_s"), _l(5), 102, 0.5))
    inits.append(fx_weight(String("bn"), _l(4), 103, 0.5))
    inits.append(t_i64(String("steps"), _l(1), _l(2)))
    inits.append(t_i64(String("st"), _l(1), _l(0)))
    inits.append(t_i64(String("en"), _l(1), _l(4)))
    inits.append(t_i64(String("ax"), _l(1), _l(3)))
    inits.append(t_i64(String("pads"), _l(8), _l(0, 0, 1, 1, 0, 0, 1, 1)))
    var nodes = List[List[UInt8]]()
    nodes.append(_n(String("Gelu"), _s("x"), _s("o1"), String("gelu_bad"), attrs1(a_str(String("approximate"), String("fast")))))
    nodes.append(_n(String("LayerNormalization"), _s("x", "ln_s"), _s("o2"), String("ln_axis"), attrs1(a_int(String("axis"), 1))))
    nodes.append(_n(String("BatchNormalization"), _s("x", "bn", "bn", "o1", "bn"), _s("o3"), String("bn_train"),
                    attrs1(a_int(String("training_mode"), 1))))
    nodes.append(_n(String("Conv"), _s("x", "w"), _s("o4"), String("conv_strides"),
                    attrs3(a_ints(String("kernel_shape"), _l(3, 3)), a_ints(String("strides"), _l(1, 2)),
                           a_ints(String("dilations"), _l(2, 1)))))
    nodes.append(_n(String("MaxPool"), _s("x"), _s("o5"), String("pool_rect"),
                    attrs2(a_ints(String("kernel_shape"), _l(2, 3)), a_int(String("storage_order"), 1))))
    nodes.append(_n(String("AveragePool"), _s("x"), _s("o6"), String("pool_pads"),
                    attrs2(a_ints(String("kernel_shape"), _l(2, 2)), a_ints(String("pads"), _l(2, 0, 0, 0)))))
    nodes.append(_n(String("Pad"), _s("x", "pads"), _s("o7"), String("pad_reflect"), attrs1(a_str(String("mode"), String("reflect")))))
    var slice_ins: List[String] = ["x", "st", "en", "ax", "steps"]
    nodes.append(_n(String("Slice"), slice_ins, _s("o8"), String("slice_steps"), no_attrs()))
    nodes.append(_n(String("ArgMax"), _s("x"), _s("o9"), String("argmax_last"),
                    attrs2(a_int(String("axis"), 1), a_int(String("select_last_index"), 1))))
    nodes.append(_n(String("GroupNormalization"), _s("x", "bn", "bn"), _s("o10"), String("gn_groups"),
                    attrs1(a_int(String("num_groups"), 3))))
    nodes.append(_n(String("Resize"), _s("x"), _s("o11"), String("resize"), no_attrs()))
    nodes.append(_n(String("Cast"), _s("x"), _s("o12"), String("cast_int"), attrs1(a_int(String("to"), 7))))
    nodes.append(_n(String("Dropout"), _s("x"), _s("o13", "mask"), String("dropout_mask"), no_attrs()))
    var outs = List[List[UInt8]]()
    for k in range(1, 12):  # small-loop(o1 .. o11)
        outs.append(value_info_open(String("o") + String(k), ONNX_F32))
    outs.append(value_info_open(String("o12"), ONNX_I64))
    outs.append(value_info_open(String("o13"), ONNX_F32))
    outs.append(value_info_open(String("mask"), ONNX_BOOL))
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, _l(2, 4, 6, 6)))
    ins.append(value_info(String("xb"), ONNX_BF16, _l(2, 3)))
    var path = write_model(d, String("refusal_sweep.onnx"), nodes, inits^, ins, outs, 20)
    var msg = _import_refusal(path, String("x"), List[Int](), False, False)
    require(msg.byte_length() > 0, "the refusal sweep imported")
    require(has(msg, "xb") and has(msg, "bfloat16 inputs"), "the bfloat16 input xb is not named: " + msg)
    var listed: List[String] = ["gelu_bad", "pool_rect", "pad_reflect", "argmax_last", "resize"]
    for i in range(len(listed)):  # small-loop(the refused nodes)
        require(has(msg, listed[i]), listed[i] + " is not named: " + msg)
    var lowered: List[String] = ["conv_strides", "slice_steps", "cast_int"]
    for i in range(len(lowered)):  # small-loop(the nodes that lower)
        require(not has(msg, lowered[i]), lowered[i] + " is named, but it lowers: " + msg)


def import_case(index: Int) raises:
    var d = scratch_dir(String("import") + String(index))
    try:
        if index == 0:
            _fixtures(d)
        elif index == 1:
            _sweeps(d)
        else:
            _refusal_sweep(d)
    except error:
        drop_dir(d)
        raise error^
    drop_dir(d)


def run_checks() raises:
    check_cases_serial("parity_a import", PARITY_IMPORT_CASES, import_case)


def test_import_fixtures_and_sweeps() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
