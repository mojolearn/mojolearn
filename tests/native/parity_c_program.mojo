# SPDX-License-Identifier: Apache-2.0
"""CAPTURED PROGRAMS, CUSTOM OPERATIONS, CHECKPOINTS AND SCANS AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09,
second run), from old tests with no successor check (parity-audit-E, verdict MISSING; the old tests are at
216b2387dc: bindings/mojolearn/tests/<file>.py, copies in ~/mojolearn-evidence/briefs-20261209/checks-c-work/old).
The Session and its Program are the members of core/schema/nn_session.json made by name and driven through
checks/native_tests/parity_c_common2.mojo (module note 1). Every reference is stated beside its check: a program's
outputs are the EAGER operations' bytes (the old `tobytes() ==`), a closed form is written out, a refusal takes the
old `match=` words.

  check_round_trips      test_session_ops_{conv,extra,pool,resize,rest}_boundary, test_nn_scatter_boundary and
                         test_nn_qkv_boundary test_program_save_load_round_trip: each graph captured in an inference
                         session, saved (verify=False), loaded by load_program and run on the same inputs gives the
                         eager bytes of every output (qkv: also the program run before the save)
  check_pool_scan_custom test_session_ops_pool_boundary test_pool_in_a_scan_cell_and_a_custom_operation: a pool in a
                         scan cell equals the per-step calls word for word; max_pool1d(2, ceil_mode) inside
                         custom_op's forward answers [[1, 3, 5, 6], [8, 10, 12, 13]] on arange(14)
  check_create_graph     test_session_ops_resize_boundary test_create_graph_through_a_layer_op_is_a_value_or_a_refusal:
                         backward(create_graph=True) through pixel_shuffle refuses in words or gives sixteen ones
  check_custom_op        test_nn_cbw_boundary: MyTanh's values and gradient equal built-in tanh's word for word and
                         custom_op answers an int (172); outputs=2 with saved [0, 2] gives two outputs of x's shape and
                         the gradient 3 (1 - tanh(x)^2) + x within 1e-5 (173); the signature refusals (174); a dropout
                         in either program refused (171); the call refusals and first order only (170)
  check_checkpoint       test_nn_ckpt_boundary: one output vs two (177), a checkpointed scan's words equal the plain
                         scan's and its final state is the one-handle form (175), create_graph refused (176), the four
                         refusals (178)
  check_scan             test_nn_scan_boundary: steps first and the final state in the init_state form (214), reverse
                         ends at step zero (215), a cell of another session needs params (213)
  check_projected_lstm   test_nn_recurrent_boundary: a projected LSTM with lengths (3, 1) leaves y / h / c / dx word
                         for word unchanged by NaN in the padding, h_n is y's last (first, reversed) step, the padded
                         rows carry the state and take a zero gradient (204); a saved projected program holds one
                         projected_lstm and three projected_lstm_output nodes and runs at other sizes with
                         dynamic_shapes=True to the eager bytes (210)
  check_mask_kinds       test_nn_qkv_boundary test_mask_kinds_and_a_fully_masked_row: the ids mask and the additive
                         (0 / -inf) mask give the same words; a row with no key left is zeros, every value finite (199)
  check_onnx_import      test_scatter_nd_nms_boundary: ONNX files the check writes (parity_c_common2.mojo's protobuf
                         writer) imported by import_model: ScatterND add and NonMaxSuppression (y, int32 (3, 3)
                         selected indices with -1 rows) (469); a Cast reading the selected indices (rows past the count
                         0) (468); Where(Cast(x > 0), Reshape(-x[x > 0], []), 7) as PyTorch's masked fill (470)

Python-only halves left out (PYTHON-BOUNDARY): `isinstance(op, int)` / `isinstance(h_n, int)` / a tuple are the
adapter's types; the core's answer is the field's rank (0: one id, 1: a list), which these checks read.
adaptive_max_pool2d(y, (None, 3)) is written (5, 3) (H is 5: None keeps it; a None inside a size tuple is the
first run's open row 655, not this one). Light: tensors of at most 4 x 2 x 7; serial (one session set per check).
"""
from std.math import inf, nan
from checks.libm_ref import tanh  # the reference math: libm (tools/identity_math_lint.py)
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_free, f64s
from native.parity_c_common import (
    Block, field_at, put_ints, put_floats, put_handle, kw_int, kw_text, kw_bool, ints1, ints2, ints3, ints4, grid,
    refused_with, accepted, all_finite,
)
from native.parity_c_common2 import (
    same_bytes, f32_words, bytes_of_f32, slice_bytes, count_text, ses_new, first_int, ids_named, t32, t32g, t_ids,
    t_fill, t_full, filled, op, op_fields, op_refusal, kx, kab, numpy_bytes, numpy_f32, grad_bytes, t_shape, backward,
    backward_refusal, t_sum, t_scale, prog_capture, prog_run, prog_run_kw, prog_out, prog_save, prog_load,
    prog_inspect, free_all, scratch_dir, drop_dir, write_bytes, onnx_f32, onnx_i64, onnx_value_info, onnx_attr_int,
    onnx_attr_ints, onnx_attr_str, onnx_node, onnx_model, import_model, ONNX_F32, ONNX_I64,
)
from native.parity_b_common import ResultArray
from mojo_api.capi_extern import MEMBER_I32


def _ramp(n: Int, scale: Float32, offset: Float32) -> List[Float32]:
    """i * scale + offset (the old tests' np.arange(n) * scale + offset)."""
    var v = List[Float32](capacity=n)
    for i in range(n):  # small-loop(fixture)
        v.append(Float32(i) * scale + offset)
    return v^


def _list2(a: Int, b: Int) -> List[Int]:
    var out: List[Int] = [a, b]
    return out^


def _list3(a: Int, b: Int, c: Int) -> List[Int]:
    var out: List[Int] = [a, b, c]
    return out^


def _rank_of(fields: List[ResultArray], name: String) raises -> Int:
    var at = field_at(fields, name)
    require(at >= 0, "no field " + name)
    return fields[at].rank


def _same_shape(got: List[Int], want: List[Int]) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(got)):  # small-loop(a rank)
        if got[i] != want[i]:
            return False
    return True


def _round_trip(s: Int, inputs: List[Int], outputs: List[Int], mut block: Block, word: String,
                also_before: Bool) raises:
    """Capture `outputs` from `inputs`, save (verify=False), load_program, run on `block`: every output's bytes equal
    the eager bytes (also_before: the captured program's own run first, as test_nn_qkv_boundary does)."""
    var expected = List[List[UInt8]]()
    for k in range(len(outputs)):  # small-loop(a program's outputs: a few)
        expected.append(numpy_bytes(s, outputs[k]))
    var p = prog_capture(s, inputs, outputs)
    var q = 0
    var directory = scratch_dir(word)
    try:
        if also_before:
            var first = prog_run(p, block)
            for k in range(len(outputs)):  # small-loop(a program's outputs)
                require(same_bytes(prog_out(first, k), expected[k]),
                        word + ": the captured program's output " + String(k) + " differs from the eager bytes")
        var path = directory + "/" + word + ".program"
        prog_save(p, path, False)
        q = prog_load(s, path)
        var again = prog_run(q, block)
        for k in range(len(outputs)):  # small-loop(a program's outputs)
            require(same_bytes(prog_out(again, k), expected[k]),
                    word + ": the loaded program's output " + String(k) + " differs from the eager bytes")
    finally:
        var held = _list2(q, p)
        free_all(held)
        drop_dir(directory)


def _conv_trip() raises:
    """test_session_ops_conv_boundary test_program_save_load_round_trip (643)."""
    var s = ses_new(False)
    try:
        var x1 = grid(56, 3, 17, 8)
        var w1 = grid(24, 5, 11, 16)
        var x2 = grid(18, 7, 13, 8)
        var w2 = grid(24, 3, 7, 16)
        var h1 = t32(s, x1, ints3(2, 4, 7))
        var hw1 = t32(s, w1, ints3(4, 2, 3))
        var h2 = t32(s, x2, ints4(1, 2, 3, 3))
        var hw2 = t32(s, w2, ints4(2, 2, 3, 2))
        var k1 = kw_int("input",h1)
        k1.put_int("weight", hw1)
        k1.put_int("stride", 2)
        k1.put_int("padding", 2)
        k1.put_int("dilation", 2)
        k1.put_int("groups", 2)
        var y1 = op(s, "conv1d", k1)
        var k2 = kw_int("input",h2)
        k2.put_int("weight", hw2)
        put_ints(k2, "stride", ints2(2, 1))
        put_ints(k2, "padding", ints2(1, 0))
        put_ints(k2, "output_padding", ints2(1, 0))
        k2.put_int("groups", 2)
        put_ints(k2, "dilation", ints2(1, 2))
        var y2 = op(s, "conv_transpose2d", k2)
        var k3 = kw_int("input",h2)
        k3.put_int("weight", t_fill(s, ints4(2, 2, 2, 2), Float32(1.0)))
        put_ints(k3, "padding", ints2(1, 0))
        put_ints(k3, "dilation", ints2(2, 1))
        var y3 = op(s, "conv2d", k3)
        var block = Block()
        block.f32(x1, ints3(2, 4, 7))
        block.f32(w1, ints3(4, 2, 3))
        block.f32(x2, ints4(1, 2, 3, 3))
        block.f32(w2, ints4(2, 2, 3, 2))
        var ins: List[Int] = [h1, hw1, h2, hw2]
        _round_trip(s, ins, _list3(y1, y2, y3), block, String("convolutions"), False)
    finally:
        pb_free(s)


def _extra_trip() raises:
    """test_session_ops_extra_boundary test_program_save_load_round_trip (647)."""
    var s = ses_new(False)
    try:
        var data: List[Float32] = [1.0, 5.0, 3.0, 5.0, 7.0, -1.0, 7.0, 2.0]
        var lens: List[Float32] = [1.0, 3.0]
        var target: List[Float32] = [0.7, 0.1, 0.1, 0.1, 0.0, 0.0, 1.0, 0.0]
        var x = t32(s, data, ints2(2, 4))
        var ln = t32(s, lens, ints2(2, 1))
        var t = t32(s, target, ints2(2, 4))
        var tk = kx("input",x)
        tk.put_int("k", 2)
        var values = first_int(op_fields(s, "topk", tk))
        var lk = kx("input",x)
        lk.put_int("axis", 1)
        var out = op(s, "add", kab(t_sum(s, values), t_sum(s, op(s, "logsumexp", lk))))
        var mk = kw_int("lengths", ln)
        mk.put_int("max_length", 4)
        var sk = kx("input",op(s, "sequence_mask", mk))
        sk.put_int("axis", 1)
        var rk = kx("input",op(s, "sum", sk))
        put_ints(rk, "shape", ints2(2, 1))
        var ck = kw_int("input", x)  # torch's names since lane w601; the per-row weight is position_weight
        ck.put_int("target", t)
        ck.put_int("position_weight", op(s, "reshape", rk))
        ck.put_bool("probabilities", True)
        out = op(s, "add", kab(out, op(s, "cross_entropy", ck)))
        var block = Block()
        block.f32(data, ints2(2, 4))
        block.f32(lens, ints2(2, 1))
        block.f32(target, ints2(2, 4))
        _round_trip(s, _list3(x, ln, t), ints1(out), block, String("extra"), False)
    finally:
        pb_free(s)


def _pool_trip() raises:
    """test_session_ops_pool_boundary test_program_save_load_round_trip (653)."""
    var s = ses_new(False)
    try:
        var a = _ramp(42, Float32(0.25), Float32(-4.0))
        var b = _ramp(70, Float32(-0.125), Float32(0.0))
        var x = t32(s, a, ints3(2, 3, 7))
        var y = t32(s, b, ints4(1, 2, 5, 7))
        var k1 = kx("input",x)
        k1.put_int("kernel_size", 2)
        k1.put_int("padding", 1)
        k1.put_int("dilation", 2)
        k1.put_bool("ceil_mode", True)
        var k2 = kx("input",y)
        k2.put_int("kernel_size", 3)
        k2.put_int("stride", 2)
        k2.put_int("padding", 1)
        k2.put_bool("count_include_pad", False)
        var k3 = kx("input",y)
        k3.put_int("kernel_size", 2)
        var k4 = kx("input",x)
        k4.put_int("output_size", 3)
        var k5 = kx("input",y)
        put_ints(k5, "output_size", ints2(5, 3))
        var outs: List[Int] = [op(s, "max_pool1d", k1), op(s, "avg_pool2d", k2), op(s, "max_pool2d", k3),
                               op(s, "adaptive_avg_pool1d", k4), op(s, "adaptive_max_pool2d", k5)]
        var block = Block()
        block.f32(a, ints3(2, 3, 7))
        block.f32(b, ints4(1, 2, 5, 7))
        _round_trip(s, _list2(x, y), outs, block, String("pools"), False)
    finally:
        pb_free(s)


def _resize_trip() raises:
    """test_session_ops_resize_boundary test_program_save_load_round_trip (659)."""
    var s = ses_new(False)
    try:
        var data = _ramp(24, Float32(0.125), Float32(0.0))
        var x = t32(s, data, ints4(1, 2, 3, 4))
        var ik = kx("input",x)
        ik.put_float("scale_factor", 1.5)
        ik.put_text("mode", "bilinear")
        var pk = kx("input", op(s, "interpolate", ik))
        var pads: List[Int] = [2, 0, 1, 1]  # lane w642 (N5): torch's pairs from the last axis, the same padding
        put_ints(pk, "pad", pads)
        pk.put_text("mode", "reflect")
        var uk = kx("input",op(s, "pad", pk))
        uk.put_int("downscale_factor", 2)
        var sk = kx("input",op(s, "pixel_unshuffle", uk))
        sk.put_int("upscale_factor", 2)
        var out = op(s, "pixel_shuffle", sk)
        var block = Block()
        block.f32(data, ints4(1, 2, 3, 4))
        _round_trip(s, ints1(x), ints1(out), block, String("resize"), False)
    finally:
        pb_free(s)


def _rest_trip() raises:
    """test_session_ops_rest_boundary test_program_save_load_round_trip (663)."""
    var s = ses_new(False)
    try:
        var x0 = grid(16, 5, 13, 4)
        var x = t32(s, x0, ints3(2, 4, 2))
        var w = t_fill(s, ints1(4), Float32(1.5))
        var b = t_fill(s, ints1(4), Float32(0.25))
        var rm = t_fill(s, ints1(4), Float32(0.0))
        var rv = t_fill(s, ints1(4), Float32(1.0))
        var bk = kw_int("input", x)
        bk.put_int("running_mean", rm)
        bk.put_int("running_var", rv)
        bk.put_int("weight", w)
        bk.put_int("bias", b)
        var gk = kw_int("input", x)
        gk.put_int("num_groups", 2)
        gk.put_int("weight", w)
        gk.put_int("bias", b)
        var y = op(s, "add", kab(op(s, "batch_norm", bk), op(s, "mish", kw_int("input", op(s, "group_norm", gk)))))
        var prk = kw_int("input", y)
        prk.put_int("weight", w)
        y = op(s, "positional_encoding", kx("input",op(s, "prelu", prk)))
        var block = Block()
        block.f32(x0, ints3(2, 4, 2))
        _round_trip(s, ints1(x), ints1(y), block, String("layers"), False)
    finally:
        pb_free(s)


def _scatter_trip() raises:
    """test_nn_scatter_boundary test_program_save_load_round_trip (217)."""
    var s = ses_new(False)
    try:
        var data = _ramp(15, Float32(1.0), Float32(0.0))
        var seg: List[Int] = [2, 0, 2, 2, 0]
        var rep = List[Int](capacity=15)
        for i in range(5):  # small-loop(5 rows)
            for _ in range(3):  # small-loop(3 columns)
                rep.append(seg[i])
        var d = t32(s, data, ints2(5, 3))
        var ids = t_ids(s, seg, ints1(5))
        var base = t_fill(s, ints2(3, 3), Float32(0.0))
        var index = t_ids(s, rep, ints2(5, 3))
        var mk = kw_int("data", d)
        mk.put_int("segment_ids", ids)
        mk.put_int("num_segments", 3)
        var ak = kx("input",base)
        ak.put_int("dim", 0)
        ak.put_int("index", index)
        ak.put_int("src", d)
        var out = op(s, "add", kab(op(s, "segment_mean", mk), op(s, "scatter_add", ak)))
        var block = Block()
        block.f32(data, ints2(5, 3))
        block.i64(seg, ints2(5, 1))  # the shape t_ids captured (`session_column`); a program keeps it exactly
        block.i64(rep, ints2(5, 3))
        _round_trip(s, _list3(d, ids, index), ints1(out), block, String("segments"), False)
    finally:
        pb_free(s)


def _attention_trip() raises:
    """test_nn_qkv_boundary test_captured_program_save_load_round_trip (198): an ids mask (2, 1, 1, 5), the second
    batch's keys 3 and 4 masked."""
    var s = ses_new(False)
    try:
        var q = grid(48, 5, 17, 8)
        var k = grid(40, 3, 13, 8)
        var v = grid(40, 7, 11, 8)
        var keep = List[Int](length=10, fill=1)
        keep[8] = 0
        keep[9] = 0
        var hq = t32(s, q, ints4(2, 2, 3, 4))
        var hk = t32(s, k, ints4(2, 1, 5, 4))
        var hv = t32(s, v, ints4(2, 1, 5, 4))
        var hm = t_ids(s, keep, ints4(2, 1, 1, 5))
        # lane w642 (N4): torch's names; two query heads over one key/value head is grouped-query attention
        var ak = kw_int("query", hq)
        ak.put_int("key", hk)
        ak.put_int("value", hv)
        ak.put_int("attn_mask", hm)
        ak.put_bool("enable_gqa", True)
        var out = op(s, "attention", ak)
        var block = Block()
        block.f32(q, ints4(2, 2, 3, 4))
        block.f32(k, ints4(2, 1, 5, 4))
        block.f32(v, ints4(2, 1, 5, 4))
        block.i64(keep, ints4(2, 1, 1, 5))
        var ins: List[Int] = [hq, hk, hv, hm]
        _round_trip(s, ins, ints1(out), block, String("attention"), True)
    finally:
        pb_free(s)


def check_round_trips() raises:
    """Rows 643 647 653 659 663 217 198."""
    _conv_trip()
    _extra_trip()
    _pool_trip()
    _resize_trip()
    _rest_trip()
    _scatter_trip()
    _attention_trip()


def check_pool_scan_custom() raises:
    """test_session_ops_pool_boundary test_pool_in_a_scan_cell_and_a_custom_operation (652)."""
    var xs = _ramp(56, Float32(0.5), Float32(0.0))  # (4, 1, 2, 7)
    var c = ses_new(False)
    var cell = 0
    var s = 0
    try:
        var state = t_fill(c, ints3(1, 2, 3), Float32(0.0))
        var x_t = t32(c, slice_f32(xs, 0, 14), ints3(1, 2, 7))
        var pk = kx("input",x_t)
        pk.put_int("output_size", 3)
        var pooled = op(c, "adaptive_avg_pool1d", pk)
        cell = prog_capture(c, _list2(state, x_t), _list2(op(c, "add", kab(state, pooled)), pooled))
        s = ses_new(False)
        var sk = Kw()
        put_handle(sk, "cell", cell)
        sk.put_int("xs", t32(s, xs, ints4(4, 1, 2, 7)))
        sk.put_int("init_state", t_fill(s, ints3(1, 2, 3), Float32(0.0)))
        var ys = ids_named(op_fields(s, "scan", sk), String("ys"))[0]
        var direct = List[UInt8]()
        for t in range(4):  # small-loop(4 steps)
            var dk = kx("input",t32(s, slice_f32(xs, 14 * t, 14), ints3(1, 2, 7)))
            dk.put_int("output_size", 3)
            var one = numpy_bytes(s, op(s, "adaptive_avg_pool1d", dk))
            for i in range(len(one)):  # small-loop(one step's bytes)
                direct.append(one[i])
        require(same_bytes(numpy_bytes(s, ys), direct), "a pool in a scan cell differs from the per-step calls")
    finally:
        var held = _list3(cell, s, c)
        free_all(held)
    # max_pool1d(2, ceil_mode=True) as custom_op's forward, its backward a pad back to (1, 2, 7)
    var x0 = _ramp(14, Float32(1.0), Float32(0.0))
    var f = ses_new(False)
    var g = ses_new(False)
    var forward = 0
    var back = 0
    var r = 0
    try:
        var fx = t32(f, x0, ints3(1, 2, 7))
        var mk = kx("input",fx)
        mk.put_int("kernel_size", 2)
        mk.put_bool("ceil_mode", True)
        forward = prog_capture(f, ints1(fx), ints1(op(f, "max_pool1d", mk)))
        var gy = t_fill(g, ints3(1, 2, 4), Float32(0.0))
        var pk = kx("input", gy)
        var pads: List[Int] = [0, 3]  # lane w642 (N5): torch's pairs from the last axis, the same padding
        put_ints(pk, "pad", pads)
        back = prog_capture(g, ints1(gy), ints1(op(g, "pad", pk)))
        r = ses_new(True)
        var ck = Kw()
        put_handle(ck, "forward", forward)
        put_handle(ck, "backward", back)
        var opid = first_int(op_fields(r, "custom_op", ck))
        var x = t32g(r, x0, ints3(1, 2, 7))
        var uk = kw_int("op", opid)
        put_ints(uk, "inputs", ints1(x))
        var y = ids_named(op_fields(r, "custom", uk), String("outputs"))[0]
        var want: List[Float32] = [1.0, 3.0, 5.0, 6.0, 8.0, 10.0, 12.0, 13.0]
        require(same_bytes(numpy_bytes(r, y), bytes_of_f32(want)),
                "max_pool1d(2, ceil_mode) inside custom_op's forward is not [[1, 3, 5, 6], [8, 10, 12, 13]]")
    finally:
        var held: List[Int] = [forward, back, r, f, g]
        free_all(held)


def slice_f32(values: List[Float32], first: Int, n: Int) -> List[Float32]:
    var out = List[Float32](capacity=n)
    for i in range(first, first + n):  # small-loop(one step's values)
        out.append(values[i])
    return out^


def check_create_graph() raises:
    """test_session_ops_resize_boundary test_create_graph_through_a_layer_op_is_a_value_or_a_refusal (656): a refusal
    in words, or the first derivative (sixteen ones: the sum of a rearrangement); never another value."""
    var s = ses_new(True)
    try:
        var x = t32g(s, _ramp(16, Float32(1.0), Float32(0.0)), ints4(1, 4, 2, 2))
        var pk = kx("input",x)
        pk.put_int("upscale_factor", 2)
        var loss = t_sum(s, op(s, "pixel_shuffle", pk))
        var said = backward_refusal(s, loss, True)
        if said.byte_length() == 0:
            var g = numpy_f32(s, op(s, "grad_tensor", kw_int("h", x)))
            require(len(g) == 16, "grad_tensor through pixel_shuffle is not 16 values")
            for i in range(16):  # small-loop(16 values)
                require(g[i] == Float32(1.0), "create_graph through pixel_shuffle gave another value than ones")
    finally:
        pb_free(s)


# ---------------------------------------------------------------------------------------------------------- custom ops


def _my_tanh(cap: Int, shape: List[Int]) raises -> List[Int]:
    """MyTanh's programs (test_nn_cbw_boundary `_my_tanh`): forward y = tanh(x), backward g * (1 - y * y)."""
    var x = t_fill(cap, shape, Float32(0.0))
    var forward = prog_capture(cap, ints1(x), ints1(op(cap, "tanh", kx("input",x))))
    var y = t_fill(cap, shape, Float32(0.0))
    var g = t_fill(cap, shape, Float32(0.0))
    var one = t_full(cap, ints2(1, 1), 1.0)
    var dy = op(cap, "mul", kab(g, op(cap, "sub", kab(one, op(cap, "mul", kab(y, y))))))
    var backward_p = prog_capture(cap, _list2(y, g), ints1(dy))
    return _list2(forward, backward_p)


def _custom_op(s: Int, forward: Int, back: Int, saved: List[Int], outputs: Int) raises -> List[ResultArray]:
    """custom_op(forward, backward, saved=, outputs=) (outputs 0: None)."""
    var k = Kw()
    put_handle(k, "forward", forward)
    put_handle(k, "backward", back)
    if len(saved) > 0:
        put_ints(k, "saved", saved)
    if outputs > 0:
        k.put_int("outputs", outputs)
    return op_fields(s, "custom_op", k)


def _custom_op_refusal(s: Int, forward: Int, back: Int, saved: List[Int], outputs: Int) raises -> String:
    try:
        _ = _custom_op(s, forward, back, saved, outputs)
    except error:
        return String(error)
    return String("")


def _custom(s: Int, opid: Int, inputs: List[Int]) raises -> List[Int]:
    var k = kw_int("op", opid)
    put_ints(k, "inputs", inputs)
    return ids_named(op_fields(s, "custom", k), String("outputs"))


def _custom_refusal(s: Int, opid: Int, inputs: List[Int]) raises -> String:
    try:
        _ = _custom(s, opid, inputs)
    except error:
        return String(error)
    return String("")


def _x85() -> List[Float32]:
    return grid(40, 7, 19, 8)


def check_custom_op() raises:
    """test_nn_cbw_boundary (rows 172 173 174 171 170)."""
    var cap = ses_new(False)
    var held = List[Int]()
    try:
        # 172: MyTanh against built-in tanh, word for word (values and gradient); custom_op answers one int
        var mt = _my_tanh(cap, ints2(8, 5))
        held.append(mt[0])
        held.append(mt[1])
        var x0 = _x85()
        var s = ses_new(True)
        var r = ses_new(True)
        held.append(s)
        held.append(r)
        var made = _custom_op(s, mt[0], mt[1], ints1(0), 0)
        require(field_at(made, String("op")) >= 0 and _rank_of(made, String("op")) == 0,
                "custom_op did not answer one int (field 'op', rank 0)")
        var opid = first_int(made)
        var w = t32g(s, x0, ints2(8, 5))
        var y = _custom(s, opid, ints1(w))[0]
        backward(s, t_scale(s, t_sum(s, y), 3.0), False)
        var rw = t32g(r, x0, ints2(8, 5))
        var ry = op(r, "tanh", kx("input",rw))
        backward(r, t_scale(r, t_sum(r, ry), 3.0), False)
        require(same_bytes(numpy_bytes(s, y), numpy_bytes(r, ry)), "MyTanh's values differ from tanh's words")
        require(same_bytes(grad_bytes(s, w), grad_bytes(r, rw)), "MyTanh's gradient differs from tanh's words")
        # 173: outputs=2, saved [0, 2] (x itself saved as output 2): d/dx (3 sum(tanh x) + 0.5 sum(x * x))
        var z = t_fill(cap, ints2(5, 3), Float32(0.0))
        var three = prog_capture(cap, ints1(z), _list3(op(cap, "tanh", kx("input",z)), op(cap, "mul", kab(z, z)), z))
        held.append(three)
        var yy = t_fill(cap, ints2(5, 3), Float32(0.0))
        var xs = t_fill(cap, ints2(5, 3), Float32(0.0))
        var g0 = t_fill(cap, ints2(5, 3), Float32(0.0))
        var g1 = t_fill(cap, ints2(5, 3), Float32(0.0))
        var one = t_full(cap, ints2(1, 1), 1.0)
        var two = t_full(cap, ints2(1, 1), 2.0)
        var left = op(cap, "mul", kab(g0, op(cap, "sub", kab(one, op(cap, "mul", kab(yy, yy))))))
        var dx = op(cap, "add", kab(left, op(cap, "mul", kab(g1, op(cap, "mul", kab(two, xs))))))
        var ins: List[Int] = [yy, xs, g0, g1]
        var back2 = prog_capture(cap, ins, ints1(dx))
        held.append(back2)
        var s2 = ses_new(True)
        held.append(s2)
        var x3 = grid(15, 4, 11, 8)
        var op2 = first_int(_custom_op(s2, three, back2, _list2(0, 2), 2))
        var w2 = t32g(s2, x3, ints2(5, 3))
        var ab = _custom(s2, op2, ints1(w2))
        require(len(ab) == 2, "custom with outputs=2 did not answer two tensors")
        require(_same_shape(t_shape(s2, ab[0]), ints2(5, 3)) and _same_shape(t_shape(s2, ab[1]), ints2(5, 3)),
                "custom's two outputs are not x's shape (5, 3)")
        var loss2 = op(s2, "add", kab(t_scale(s2, t_sum(s2, ab[0]), 3.0), t_scale(s2, t_sum(s2, ab[1]), 0.5)))
        backward(s2, loss2, False)
        var got = f32_words(grad_bytes(s2, w2))
        require(len(got) == 15, "the gradient is not (5, 3)")
        for i in range(15):  # small-loop(15 values)
            var xv = Float64(x3[i])
            var t = tanh(xv)
            var want = 3.0 * (1.0 - t * t) + xv  # reference: the definition, in float64
            var diff = Float64(got[i]) - want
            if diff < 0:
                diff = -diff
            var tol = 1e-5 + 1e-5 * (want if want >= 0 else -want)
            require(diff <= tol, "outputs=2 gradient " + String(i) + ": " + String(got[i]) + ", want " + String(want))
        # 174: the signature mismatches, by name
        var mt4 = _my_tanh(cap, ints2(4, 3))
        held.append(mt4[0])
        held.append(mt4[1])
        var x4 = t_fill(cap, ints2(4, 3), Float32(0.0))
        var two_out = prog_capture(cap, ints1(x4), _list2(op(cap, "tanh", kx("input",x4)), x4))
        held.append(two_out)
        var g4 = t_fill(cap, ints2(4, 3), Float32(0.0))
        var one_in = prog_capture(cap, ints1(g4), ints1(op(cap, "tanh", kx("input",g4))))
        held.append(one_in)
        var y4 = t_fill(cap, ints2(4, 3), Float32(0.0))
        var gs = t_fill(cap, ints2(1, 3), Float32(0.0))
        var wrong_grad = prog_capture(cap, _list2(y4, gs), ints1(gs))
        held.append(wrong_grad)
        var y5 = t_fill(cap, ints2(4, 3), Float32(0.0))
        var g5 = t_fill(cap, ints2(4, 3), Float32(0.0))
        var wrong_out = prog_capture(cap, _list2(y5, g5), ints1(t_sum(cap, g5)))
        held.append(wrong_out)
        var weight = t_fill(cap, ints2(4, 3), Float32(1.0))
        var reads_param = prog_capture(cap, ints1(x4), ints1(op(cap, "mul", kab(x4, weight))))
        held.append(reads_param)
        var s4 = ses_new(True)
        held.append(s4)
        refused_with(_custom_op_refusal(s4, mt4[0], one_in, ints1(0), 0),
                     "the backward program takes 1 inputs; it must take 2", "custom_op backward of one input")
        refused_with(_custom_op_refusal(s4, mt4[0], wrong_grad, ints1(0), 0),
                     "backward input 1 (the gradient of output 0) has shape", "custom_op wrong gradient input")
        refused_with(_custom_op_refusal(s4, mt4[0], wrong_out, ints1(0), 0), "gradient 0 has shape",
                     "custom_op wrong gradient output")
        refused_with(_custom_op_refusal(s4, mt4[0], mt4[1], ints1(3), 0),
                     "saved entry 0 names forward output 3, which does not exist", "custom_op saved [3]")
        refused_with(_custom_op_refusal(s4, two_out, one_in, List[Int](), 1),
                     "forward output 1 is neither returned nor saved", "custom_op outputs=1 of two")
        refused_with(_custom_op_refusal(s4, reads_param, mt4[1], ints1(0), 0),
                     "reads 1 session tensors as parameters", "custom_op forward reading a parameter")
        refused_with(_custom_refusal(s4, 99, ints1(t_fill(s4, ints2(4, 3), Float32(0.0)))),
                     "is not a custom operation of this session", "custom(99, ...)")
        # 171: a dropout inside either program, refused at bind
        var dk = kx("input",x4)
        dk.put_float("p", 0.5)
        dk.put_int("seed", 7)
        var drop_forward = prog_capture(cap, ints1(x4), ints1(op(cap, "tanh", kx("input",op(cap, "dropout", dk)))))
        held.append(drop_forward)
        var y6 = t_fill(cap, ints2(4, 3), Float32(0.0))
        var g6 = t_fill(cap, ints2(4, 3), Float32(0.0))
        var gk = kx("input",g6)
        gk.put_float("p", 0.5)
        gk.put_int("seed", 7)
        var drop_backward = prog_capture(cap, _list2(y6, g6), ints1(op(cap, "dropout", gk)))
        held.append(drop_backward)
        refused_with(_custom_op_refusal(s4, drop_forward, mt4[1], ints1(0), 0),
                     "the forward program holds a dropout (node 0)", "a dropout in the forward program")
        refused_with(_custom_op_refusal(s4, mt4[0], drop_backward, ints1(0), 0),
                     "the backward program holds a dropout (node 0)", "a dropout in the backward program")
        # 170: the call refusals and first order only
        var s5 = ses_new(True)
        held.append(s5)
        var op5 = first_int(_custom_op(s5, mt4[0], mt4[1], ints1(0), 0))
        var zz = t_fill(s5, ints2(4, 3), Float32(0.0))
        refused_with(_custom_refusal(s5, op5, _list2(zz, t_fill(s5, ints2(4, 3), Float32(0.0)))),
                     "takes 1 inputs, got 2", "custom with two inputs")
        refused_with(_custom_refusal(s5, op5, ints1(t_fill(s5, ints3(2, 4, 3), Float32(0.0)))),
                     "the rank must match", "custom of a rank-3 input")
        var w5 = t32g(s5, filled(ints2(4, 3), Float32(0.0)), ints2(4, 3))
        var loss5 = t_sum(s5, _custom(s5, op5, ints1(w5))[0])
        refused_with(backward_refusal(s5, loss5, True), "first order only", "backward(create_graph=True)")
        var hk = kw_int("loss", loss5)
        put_ints(hk, "params", ints1(w5))
        put_ints(hk, "v", ints1(t_full(s5, ints2(4, 3), 1.0)))
        refused_with(op_refusal(s5, "hvp", hk), "first order only", "hvp through a custom operation")
    finally:
        # programs first, then the record sessions, then the capture session they hold
        free_all(held)
        pb_free(cap)


# ---------------------------------------------------------------------------------------------------------- checkpoint


comptime _B = 2
comptime _F = 3
comptime _H = 4
comptime _T = 5


def _segment(c: Int, two: Bool) raises -> List[Int]:
    """test_nn_ckpt_boundary `_segment`: [the program, w1, w2]."""
    var x = t_fill(c, ints2(_B, _F), Float32(0.0))
    var w1 = t_fill(c, ints2(_F, _H), Float32(0.2))
    var w2 = t_fill(c, ints2(_H, _F), Float32(-0.1))
    var h = op(c, "tanh", kx("input",op(c, "matmul", kab(x, w1))))
    var y = op(c, "tanh", kx("input",op(c, "matmul", kab(h, w2))))
    var outs = ints1(y)
    if two:
        outs.append(h)
    var p = prog_capture(c, ints1(x), outs)
    return _list3(p, w1, w2)


def _cell(c: Int) raises -> Int:
    """`_cell`: h2 = tanh(x @ w + h), outputs [h2, h2] (the new state, the step output)."""
    var h = t_fill(c, ints2(_B, _H), Float32(0.0))
    var x = t_fill(c, ints2(_B, _F), Float32(0.0))
    var w = t_fill(c, ints2(_F, _H), Float32(0.1))
    var h2 = op(c, "tanh", kx("input",op(c, "add", kab(op(c, "matmul", kab(x, w)), h))))
    return prog_capture(c, _list2(h, x), _list2(h2, h2))


def _x6() -> List[Float32]:
    return _ramp(_B * _F, Float32(0.1), Float32(0.0))


def _ckpt_kw(seg: Int, inputs: List[Int]) -> Kw:
    var k = Kw()
    put_handle(k, "segment", seg)
    put_ints(k, "inputs", inputs)
    return k^


def check_checkpoint() raises:
    """test_nn_ckpt_boundary (rows 177 175 176 178)."""
    var c = ses_new(False)
    var held = List[Int]()
    try:
        # 177: one output answers one tensor, two answer two; output 0 the same words
        var one = _segment(c, False)
        var two = _segment(c, True)
        held.append(one[0])
        held.append(two[0])
        var x = t32(c, _x6(), ints2(_B, _F))
        var y = ids_named(op_fields(c, "checkpoint", _ckpt_kw(one[0], ints1(x))), String("outputs"))
        require(len(y) == 1, "checkpoint of a one-output segment answered " + String(len(y)) + " tensors")
        require(_same_shape(t_shape(c, y[0]), ints2(_B, _F)), "checkpoint's output is not (B, F)")
        var got = ids_named(op_fields(c, "checkpoint", _ckpt_kw(two[0], ints1(x))), String("outputs"))
        require(len(got) == 2, "checkpoint of a two-output segment answered " + String(len(got)) + " tensors")
        require(_same_shape(t_shape(c, got[1]), ints2(_B, _H)), "checkpoint's second output is not (B, H)")
        require(same_bytes(numpy_bytes(c, got[0]), numpy_bytes(c, y[0])), "the two segments' output 0 differ")
        # 178: the refusals name the mismatch
        refused_with(op_refusal(c, "checkpoint", _ckpt_kw(one[0], _list2(x, x))), "the segment takes 1 inputs",
                     "checkpoint of two inputs")
        refused_with(op_refusal(c, "checkpoint", _ckpt_kw(one[0], ints1(t_fill(c, ints2(_B, 5), Float32(0.0))))),
                     "input 0 is (2, 5) but the segment's input 0 is (2, 3)", "checkpoint of a (2, 5) input")
        var pk = _ckpt_kw(one[0], ints1(x))
        put_ints(pk, "params", ints1(one[1]))
        refused_with(op_refusal(c, "checkpoint", pk), "the segment reads 2 parameters; params names 1",
                     "checkpoint params of one")
        var ck = _ckpt_kw(one[0], ints1(x))
        ck.put_int("counter", -1)
        refused_with(op_refusal(c, "checkpoint", ck), "counter must be >= 0", "checkpoint counter -1")
        # 175: a checkpointed scan returns the plain scan's words and its final state as one tensor (rank 0)
        var cell = _cell(c)
        held.append(cell)
        var s = ses_new(True)
        held.append(s)
        var xs = t32g(s, _ramp(_T * _B * _F, Float32(0.02), Float32(0.0)), ints3(_T, _B, _F))
        var h0 = t32g(s, filled(ints2(_B, _H), Float32(0.0)), ints2(_B, _H))
        var w = t32g(s, filled(ints2(_F, _H), Float32(0.1)), ints2(_F, _H))
        var sk = Kw()
        put_handle(sk, "cell", cell)
        sk.put_int("xs", xs)
        sk.put_int("init_state", h0)
        put_ints(sk, "params", ints1(w))
        sk.put_int("checkpoint_every", 2)
        var scanned = op_fields(s, "scan", sk)
        require(_rank_of(scanned, String("final_state")) == 0,
                "a checkpointed scan of one init_state tensor did not answer its final state as one tensor")
        var ys = ids_named(scanned, String("ys"))[0]
        var plain_k = Kw()
        put_handle(plain_k, "cell", cell)
        plain_k.put_int("xs", xs)
        plain_k.put_int("init_state", h0)
        put_ints(plain_k, "params", ints1(w))
        var ys_plain = ids_named(op_fields(s, "scan", plain_k), String("ys"))[0]
        require(same_bytes(numpy_bytes(s, ys), numpy_bytes(s, ys_plain)), "the checkpointed scan's words differ")
        backward(s, t_sum(s, op(s, "mul", kab(ys, ys))), False)
        require(len(grad_bytes(s, h0)) == 4 * _B * _H, "grad(h0) is not (B, H)")
        # 176: create_graph through a checkpointed segment
        var s2 = ses_new(True)
        held.append(s2)
        var w1 = t32g(s2, filled(ints2(_F, _H), Float32(0.2)), ints2(_F, _H))
        var w2 = t32g(s2, filled(ints2(_H, _F), Float32(-0.1)), ints2(_H, _F))
        var gk = _ckpt_kw(one[0], ints1(t32(s2, _x6(), ints2(_B, _F))))
        put_ints(gk, "params", _list2(w1, w2))
        var y2 = ids_named(op_fields(s2, "checkpoint", gk), String("outputs"))[0]
        refused_with(backward_refusal(s2, t_sum(s2, y2), True), "first order only",
                     "backward(create_graph=True) through a checkpoint")
    finally:
        free_all(held)
        pb_free(c)


def _scan_kw(cell: Int, xs: Int) -> Kw:
    var k = Kw()
    put_handle(k, "cell", cell)
    k.put_int("xs", xs)
    return k^


def check_scan() raises:
    """test_nn_scan_boundary (rows 214 215 213)."""
    var s = ses_new(False)
    var held = List[Int]()
    try:
        var cell = _cell(s)
        held.append(cell)
        var xs_v = _ramp(_T * _B * _F, Float32(0.02), Float32(0.0))
        var xs = t32(s, xs_v, ints3(_T, _B, _F))
        # 214: ys (T, B, H), ys[-1] == h_n; a tensor init_state answers one tensor (rank 0), a list a list (rank 1)
        var k1 = _scan_kw(cell, xs)
        k1.put_int("init_state", t_fill(s, ints2(_B, _H), Float32(0.0)))
        var r1 = op_fields(s, "scan", k1)
        require(_rank_of(r1, String("final_state")) == 0, "scan of a tensor init_state: final state not one tensor")
        var ys = ids_named(r1, String("ys"))[0]
        var h_n = ids_named(r1, String("final_state"))[0]
        require(_same_shape(t_shape(s, ys), ints3(_T, _B, _H)), "scan's ys is not (T, B, H)")
        var words = _B * _H
        require(same_bytes(slice_bytes(numpy_bytes(s, ys), (_T - 1) * words, words), numpy_bytes(s, h_n)),
                "ys[-1] differs from the final state")
        var k2 = _scan_kw(cell, xs)
        put_ints(k2, "init_state", ints1(t_fill(s, ints2(_B, _H), Float32(0.0))))
        var r2 = op_fields(s, "scan", k2)
        require(_rank_of(r2, String("final_state")) == 1 and len(ids_named(r2, String("final_state"))) == 1,
                "scan of a one-tensor init_state list: final state not a list of one")
        require(same_bytes(numpy_bytes(s, ids_named(r2, String("ys"))[0]), numpy_bytes(s, ys)),
                "scan's ys differ between the tensor and the list init_state")
        # 215: reverse keeps time order and ends at step zero
        var k3 = _scan_kw(cell, t32(s, xs_v, ints3(_T, _B, _F)))
        k3.put_int("init_state", t_fill(s, ints2(_B, _H), Float32(0.0)))
        k3.put_bool("reverse", True)
        var r3 = op_fields(s, "scan", k3)
        require(same_bytes(slice_bytes(numpy_bytes(s, ids_named(r3, String("ys"))[0]), 0, words),
                           numpy_bytes(s, ids_named(r3, String("final_state"))[0])),
                "a reversed scan's ys[0] differs from its final state")
        # 213: a cell of another session needs params=
        var r = ses_new(True)
        held.append(r)
        var k4 = _scan_kw(cell, t32(r, xs_v, ints3(_T, _B, _F)))
        k4.put_int("init_state", t_fill(r, ints2(_B, _H), Float32(0.0)))
        refused_with(op_refusal(r, "scan", k4), "pass params= with this Session's tensors",
                     "a cell of another session without params")
        var w = t32g(r, filled(ints2(_F, _H), Float32(0.1)), ints2(_F, _H))
        var h0 = t32g(r, filled(ints2(_B, _H), Float32(0.0)), ints2(_B, _H))
        var k5 = _scan_kw(cell, t32(r, xs_v, ints3(_T, _B, _F)))
        k5.put_int("init_state", h0)
        put_ints(k5, "params", ints1(w))
        var ys5 = ids_named(op_fields(r, "scan", k5), String("ys"))[0]
        backward(r, op(r, "mean", kx("input",op(r, "mul", kab(ys5, ys5)))), False)
        var gw = f32_words(grad_bytes(r, w))
        var gw64 = List[Float64](capacity=len(gw))
        var any_nonzero = False
        for i in range(len(gw)):  # small-loop(12 values)
            gw64.append(Float64(gw[i]))
            if gw[i] != Float32(0.0):
                any_nonzero = True
        require(all_finite(gw64) and any_nonzero, "grad(w) through another session's cell is not finite and nonzero")
        require(len(grad_bytes(r, h0)) == 4 * _B * _H, "grad(h0) is not (B, H)")
    finally:
        free_all(held)
        pb_free(s)


# ---------------------------------------------------------------------------------------------------------- lstm


def _proj_weights(s: Int) raises -> List[Int]:
    """test_nn_recurrent_boundary `_projection_weights`: weight_ih (12, 2), weight_hh (12, 2), bias_ih (1, 12),
    bias_hh (1, 12), weight_hr (2, 3), filled (i + 1) / 16."""
    var shapes: List[List[Int]] = [ints2(12, 2), ints2(12, 2), ints2(1, 12), ints2(1, 12), ints2(2, 3)]
    var out = List[Int]()
    for i in range(5):  # small-loop(5 weights)
        out.append(t_fill(s, shapes[i], Float32(i + 1) / Float32(16.0)))
    return out^


def _lstm_kw(x: Int, w: List[Int], h0: Int, c0: Int) -> Kw:
    var k = kx("input",x)
    k.put_int("weight_ih", w[0])
    k.put_int("weight_hh", w[1])
    k.put_int("bias_ih", w[2])
    k.put_int("bias_hh", w[3])
    k.put_int("h_0", h0)
    k.put_int("c_0", c0)
    k.put_int("weight_hr", w[4])
    k.put_bool("return_state", True)
    return k^


def _lstm_eval(padding: Float32, reverse: Bool) raises -> List[List[UInt8]]:
    """`evaluate(padding)`: y, h, c and dx bytes of the projected LSTM with lengths (3, 1)."""
    var data = _ramp(12, Float32(0.0625), Float32(0.0))  # (3, 2, 2): arange(12) / 16
    for t in range(1, 3):  # small-loop(steps 1 and 2 of batch row 1)
        data[t * 4 + 2] = padding
        data[t * 4 + 3] = padding
    var h0: List[Float32] = [0.125, -0.25, 0.5, 0.25]
    var s = ses_new(True)
    var out = List[List[UInt8]]()
    try:
        var x = t32g(s, data, ints3(3, 2, 2))
        var w = _proj_weights(s)
        var k = _lstm_kw(x, w, t32(s, h0, ints2(2, 2)), t_fill(s, ints2(2, 3), Float32(0.125)))
        var lens: List[Float32] = [3.0, 1.0]
        k.put_int("lengths", t32(s, lens, ints1(2)))
        k.put_bool("reverse", reverse)
        var r = op_fields(s, "lstm", k)
        var y = ids_named(r, String("output"))[0]
        var hc = ids_named(r, String("state"))
        require(len(hc) == 2, "lstm(return_state=True) did not answer (h, c)")
        backward(s, op(s, "add", kab(t_sum(s, y), t_sum(s, hc[1]))), False)
        out.append(numpy_bytes(s, y))
        out.append(numpy_bytes(s, hc[0]))
        out.append(numpy_bytes(s, hc[1]))
        out.append(grad_bytes(s, x))
    finally:
        pb_free(s)
    return out^


def check_projected_lstm() raises:
    """test_nn_recurrent_boundary test_projected_lstm_masks_padding_and_carries_state (204) and
    test_saved_projected_program_resizes_all_three_outputs (210)."""
    var names: List[String] = ["y", "h", "c", "dx"]
    for rv in range(2):  # small-loop(forward and reverse)
        var reverse = rv == 1
        var clean = _lstm_eval(Float32(0.0), reverse)
        var polluted = _lstm_eval(nan[DType.float32](), reverse)
        for k in range(4):  # small-loop(4 results)
            var v = f32_words(clean[k])
            var v64 = List[Float64](capacity=len(v))
            for i in range(len(v)):  # small-loop(a result's values)
                v64.append(Float64(v[i]))
            require(all_finite(v64), names[k] + " is not finite (reverse " + String(reverse) + ")")
            require(same_bytes(clean[k], polluted[k]),
                    "NaN in the padding changed " + names[k] + "'s words (reverse " + String(reverse) + ")")
        var y = f32_words(clean[0])
        var h = f32_words(clean[1])
        var g = f32_words(clean[3])
        require(len(y) == 12 and len(f32_words(clean[2])) == 6, "y is not (3, 2, 2) or c not (2, 3)")
        var step = 0 if reverse else 2
        for i in range(4):  # small-loop(h's 4 values)
            require(h[i] == y[step * 4 + i], "h differs from y[" + String(step) + "]")
        # the padded steps of row 1 carry its state: h0[1] reversed, y[0, 1] forward; their gradient is zero
        var carried0 = Float32(0.5) if reverse else y[2]
        var carried1 = Float32(0.25) if reverse else y[3]
        for t in range(1, 3):  # small-loop(2 padded steps)
            require(y[t * 4 + 2] == carried0 and y[t * 4 + 3] == carried1,
                    "padded step " + String(t) + " does not carry the state (reverse " + String(reverse) + ")")
            require(g[t * 4 + 2] == Float32(0.0) and g[t * 4 + 3] == Float32(0.0),
                    "padded step " + String(t) + " took a gradient")
    # 210: the saved projected program, its nodes, and runs at other sizes with dynamic_shapes=True
    var directory = scratch_dir(String("dynamic"))
    var path = directory + "/dynamic.mlp"
    var s = ses_new(False)
    var p = 0
    try:
        var w = _proj_weights(s)
        var x = t32(s, _ramp(12, Float32(1.0 / 32.0), Float32(0.0)), ints3(3, 2, 2))
        var h = t_fill(s, ints2(2, 2), Float32(0.25))
        var c = t_fill(s, ints2(2, 3), Float32(-0.125))
        var r = op_fields(s, "lstm", _lstm_kw(x, w, h, c))
        var hc = ids_named(r, String("state"))
        p = prog_capture(s, _list3(x, h, c), _list3(ids_named(r, String("output"))[0], hc[0], hc[1]))
        prog_save(p, path, False)
    finally:
        var held = _list2(p, s)
        free_all(held)
    var ts = ses_new(False)
    var q = 0
    try:
        q = prog_load(ts, path)
        var report = prog_inspect(q)
        require(count_text(report, "\"projected_lstm\"") == 1, "the loaded program holds not one projected_lstm")
        require(count_text(report, "\"projected_lstm_output\"") == 3,
                "the loaded program holds not three projected_lstm_output")
        var dims: List[List[Int]] = [ints2(2, 3), ints2(4, 2)]
        for d in range(2):  # small-loop(2 sizes)
            var steps = dims[d][0]
            var batch = dims[d][1]
            var xv = _ramp(steps * batch * 2, Float32(1.0 / 32.0), Float32(0.0))
            var block = Block()
            block.f32(xv, ints3(steps, batch, 2))
            block.f32(filled(ints2(batch, 2), Float32(0.25)), ints2(batch, 2))
            block.f32(filled(ints2(batch, 3), Float32(-0.125)), ints2(batch, 3))
            var actual = prog_run_kw(q, block, kw_bool("dynamic_shapes", True))
            var e = ses_new(False)
            try:
                var ew = _proj_weights(e)
                var ex = t32(e, xv, ints3(steps, batch, 2))
                var er = op_fields(e, "lstm", _lstm_kw(ex, ew, t_fill(e, ints2(batch, 2), Float32(0.25)),
                                                       t_fill(e, ints2(batch, 3), Float32(-0.125))))
                var ehc = ids_named(er, String("state"))
                var want = _list3(ids_named(er, String("output"))[0], ehc[0], ehc[1])
                for k in range(3):  # small-loop(3 outputs)
                    require(same_bytes(prog_out(actual, k), numpy_bytes(e, want[k])),
                            "the loaded program's output " + String(k) + " at (" + String(steps) + ", "
                            + String(batch) + ") differs from the eager bytes")
            finally:
                pb_free(e)
    finally:
        var held = _list2(q, ts)
        free_all(held)
        drop_dir(directory)


def check_mask_kinds() raises:
    """test_nn_qkv_boundary test_mask_kinds_and_a_fully_masked_row (199)."""
    var s = ses_new(False)
    try:
        var hq = t32(s, grid(8, 5, 13, 8), ints4(1, 1, 2, 4))
        var hk = t32(s, grid(12, 3, 11, 8), ints4(1, 1, 3, 4))
        var hv = t32(s, grid(6, 7, 9, 8), ints4(1, 1, 3, 2))
        var keep: List[Int] = [1, 0, 1, 0, 0, 0]
        var add_mask = List[Float32](capacity=6)
        for i in range(6):  # small-loop(6 mask values)
            add_mask.append(Float32(0.0) if keep[i] == 1 else -inf[DType.float32]())
        var k1 = kw_int("query", hq)
        k1.put_int("key", hk)
        k1.put_int("value", hv)
        k1.put_int("attn_mask", t_ids(s, keep, ints2(2, 3)))
        var boolean = numpy_bytes(s, op(s, "attention", k1))
        var k2 = kw_int("query", hq)
        k2.put_int("key", hk)
        k2.put_int("value", hv)
        k2.put_int("attn_mask", t32(s, add_mask, ints2(2, 3)))
        var additive = numpy_bytes(s, op(s, "attention", k2))
        require(same_bytes(boolean, additive), "the ids mask and the additive mask give other words")
        var v = f32_words(boolean)
        require(len(v) == 4, "attention is not (1, 1, 2, 2)")
        require(v[2] == Float32(0.0) and v[3] == Float32(0.0), "the fully masked row is not zeros")
        var v64 = List[Float64](capacity=4)
        for i in range(4):  # small-loop(4 values)
            v64.append(Float64(v[i]))
        require(all_finite(v64), "attention with a fully masked row is not finite")
    finally:
        pb_free(s)


def _texts(a: String, b: String) -> List[String]:
    var out: List[String] = [a, b]
    return out^


def _texts1(a: String) -> List[String]:
    var out: List[String] = [a]
    return out^


def _nms_model(path: String, read_by_another: Bool) raises:
    """test_scatter_nd_nms_boundary `_nms_model`: ScatterND (reduction add) of u into x at rows (1, 1, 3), and
    NonMaxSuppression of ONNX's six test boxes (max 3, iou 0.5, score 0.4); with `read_by_another` a Cast reads the
    selected indices."""
    var boxes: List[Float32] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.1, 1.0, 1.1, 0.0, -0.1, 1.0, 0.9,
                                0.0, 10.0, 1.0, 11.0, 0.0, 10.1, 1.0, 11.1, 0.0, 100.0, 1.0, 101.0]
    var inits = List[List[UInt8]]()
    inits.append(onnx_f32(String("boxes"), ints3(1, 6, 4), boxes))
    var idx: List[Int] = [1, 1, 3]
    inits.append(onnx_i64(String("idx"), ints2(3, 1), idx))
    inits.append(onnx_i64(String("mo"), ints1(1), ints1(3)))
    var iou: List[Float32] = [0.5]
    var st: List[Float32] = [0.4]
    inits.append(onnx_f32(String("iou"), ints1(1), iou))
    inits.append(onnx_f32(String("st"), ints1(1), st))
    var nodes = List[List[UInt8]]()
    var scatter_attrs = List[List[UInt8]]()
    scatter_attrs.append(onnx_attr_str(String("reduction"), String("add")))
    var sin: List[String] = ["x", "idx", "u"]
    nodes.append(onnx_node(String("ScatterND"), sin, _texts1("y"), String("scatter_add"), scatter_attrs))
    var nin: List[String] = ["boxes", "scores", "mo", "iou", "st"]
    nodes.append(onnx_node(String("NonMaxSuppression"), nin, _texts1("sel"), String("nms"), List[List[UInt8]]()))
    var outputs = List[List[UInt8]]()
    outputs.append(onnx_value_info(String("y"), ONNX_F32, ints2(4, 2)))
    if read_by_another:
        var cast_attrs = List[List[UInt8]]()
        cast_attrs.append(onnx_attr_int(String("to"), 1))
        nodes.append(onnx_node(String("Cast"), _texts1("sel"), _texts1("self"), String("read_sel"), cast_attrs))
        outputs.append(onnx_value_info(String("self"), ONNX_F32, ints2(-1, 3)))
    else:
        outputs.append(onnx_value_info(String("sel"), ONNX_I64, ints2(-1, 3)))
    var inputs = List[List[UInt8]]()
    inputs.append(onnx_value_info(String("x"), ONNX_F32, ints2(4, 2)))
    inputs.append(onnx_value_info(String("u"), ONNX_F32, ints2(3, 2)))
    inputs.append(onnx_value_info(String("scores"), ONNX_F32, ints3(1, 1, 6)))
    write_bytes(path, onnx_model(nodes, inits, inputs, outputs))


def _nms_block(x: List[Float32], u: List[Float32]) -> Block:
    var scores: List[Float32] = [0.9, 0.75, 0.6, 0.95, 0.5, 0.3]
    var block = Block()
    block.f32(x, ints2(4, 2))
    block.f32(u, ints2(3, 2))
    block.f32(scores, ints3(1, 1, 6))
    return block^


def _i32_words(data: List[UInt8]) -> List[Int]:
    var n = len(data) // 4
    var out = List[Int](capacity=n)
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(n):  # small-loop(a few ints)
        out.append(Int(p[i]))
    _ = len(data)
    return out^


def check_onnx_import() raises:
    """test_scatter_nd_nms_boundary test_import_scatter_nd_and_nms (469), test_import_a_reader_of_nms (468) and
    test_masked_fill_of_a_scalar_follows_pytorch_with_several_true_positions (470): ONNX files written by the check
    (parity_c_common2.mojo's writer), imported by import_model and run."""
    var directory = scratch_dir(String("onnx"))
    var held = List[Int]()
    try:
        # 469: y = x with rows 1 += u0 + u1 and 3 += u2; sel int32 (3, 3) [[0, 0, 3], [0, 0, 0], [-1, -1, -1]]
        var p1 = directory + "/scatter_nms.onnx"
        _nms_model(p1, False)
        var prog = import_model(p1)
        held.append(prog)
        var x = _ramp(8, Float32(1.0), Float32(0.0))
        var u: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        var b1 = _nms_block(x, u)
        var r1 = prog_run(prog, b1)
        var want_y = x.copy()
        want_y[2] += u[0] + u[2]
        want_y[3] += u[1] + u[3]
        want_y[6] += u[4]
        want_y[7] += u[5]
        require(same_bytes(prog_out(r1, 0), bytes_of_f32(want_y)), "imported ScatterND (add) is not x + u at (1, 1, 3)")
        var at = field_at(r1, String("outputs.1"))  # lane core12: the per-output LIST (was "output1")
        require(at >= 0 and r1[at].dtype == MEMBER_I32, "the imported NonMaxSuppression output is not int32")
        require(r1[at].rows == 3 and r1[at].cols == 3, "the imported NonMaxSuppression output is not (3, 3)")
        var sel = _i32_words(r1[at].data)
        var want_sel: List[Int] = [0, 0, 3, 0, 0, 0, -1, -1, -1]
        require(len(sel) == 9, "selected indices are not 9 values")
        for i in range(9):  # small-loop(9 values)
            require(sel[i] == want_sel[i], "selected index " + String(i) + " is " + String(sel[i]))
        # 468: a Cast reading the selected indices: a float (3, 3), the rows past the selected count 0
        var p2 = directory + "/nms_read.onnx"
        _nms_model(p2, True)
        var reader = import_model(p2)
        held.append(reader)
        var b2 = _nms_block(filled(ints2(4, 2), Float32(0.0)), filled(ints2(3, 2), Float32(0.0)))
        var r2 = prog_run(reader, b2)
        var want_rows: List[Float32] = [0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        require(same_bytes(prog_out(r2, 1), bytes_of_f32(want_rows)),
                "the Cast of the selected indices is not [[0, 0, 3], [0, 0, 0], [0, 0, 0]]")
        # 470: Where(Cast(x > 0), Reshape(-x[x > 0], []), 7) with four true positions: PyTorch's masked fill
        var inits = List[List[UInt8]]()
        inits.append(onnx_f32(String("zero"), List[Int](), List[Float32](length=1, fill=Float32(0.0))))
        inits.append(onnx_i64(String("scalar"), ints1(0), List[Int]()))
        inits.append(onnx_f32(String("base"), ints2(2, 3), filled(ints2(2, 3), Float32(7.0))))
        var nodes = List[List[UInt8]]()
        var none = List[List[UInt8]]()
        nodes.append(onnx_node(String("Greater"), _texts("x", "zero"), _texts1("m"), String("positive"), none))
        nodes.append(onnx_node(String("NonZero"), _texts1("m"), _texts1("nz"), String("nz"), none))
        var perm = List[List[UInt8]]()
        perm.append(onnx_attr_ints(String("perm"), ints2(1, 0)))
        nodes.append(onnx_node(String("Transpose"), _texts1("nz"), _texts1("t"), String("t"), perm))
        nodes.append(onnx_node(String("GatherND"), _texts("x", "t"), _texts1("g"), String("g"), none))
        nodes.append(onnx_node(String("Neg"), _texts1("g"), _texts1("v"), String("neg"), none))
        nodes.append(onnx_node(String("Reshape"), _texts("v", "scalar"), _texts1("r"), String("to_scalar"), none))
        var to9 = List[List[UInt8]]()
        to9.append(onnx_attr_int(String("to"), 9))
        nodes.append(onnx_node(String("Cast"), _texts1("m"), _texts1("cm"), String("cast_m"), to9))
        var win: List[String] = ["cm", "r", "base"]
        nodes.append(onnx_node(String("Where"), win, _texts1("y"), String("masked_fill"), none))
        var ins = List[List[UInt8]]()
        ins.append(onnx_value_info(String("x"), ONNX_F32, ints2(2, 3)))
        var outs = List[List[UInt8]]()
        outs.append(onnx_value_info(String("y"), ONNX_F32, ints2(2, 3)))
        var p3 = directory + "/masked_fill.onnx"
        write_bytes(p3, onnx_model(nodes, inits, ins, outs))
        var filler = import_model(p3)
        held.append(filler)
        var xv: List[Float32] = [1.5, -2.0, 0.25, 3.0, 0.0, 4.0]
        var b3 = Block()
        b3.f32(xv, ints2(2, 3))
        var want3 = List[Float32](capacity=6)
        for i in range(6):  # small-loop(6 values): np.where(x > 0, -x, 7)
            want3.append(-xv[i] if xv[i] > Float32(0.0) else Float32(7.0))
        require(same_bytes(prog_out(prog_run(filler, b3), 0), bytes_of_f32(want3)),
                "the imported masked fill of a scalar is not PyTorch's (every true position its own -x)")
    finally:
        free_all(held)
        drop_dir(directory)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_round_trips()
        elif which == 1:
            check_pool_scan_custom()
        elif which == 2:
            check_create_graph()
        elif which == 3:
            check_custom_op()
        elif which == 4:
            check_checkpoint()
        elif which == 5:
            check_scan()
        elif which == 6:
            check_projected_lstm()
        elif which == 7:
            check_mask_kinds()
        else:
            check_onnx_import()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["round_trips", "pool_scan_custom", "create_graph", "custom_op", "checkpoint", "scan",
                               "projected_lstm", "mask_kinds", "onnx_import"]
    for k in range(len(names)):  # small-loop(9 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c program"))
