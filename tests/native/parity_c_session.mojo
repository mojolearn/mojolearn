# SPDX-License-Identifier: Apache-2.0
"""ops.Session OPERATIONS AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09): the shapes and refusal words of the
Session's convolution, pool, resize / pad, extra, rest (norms, attention, losses), flip, scatter / segment, per-step
loss, recurrent, attention and non-maximum-suppression operations, from old tests with no successor check
(parity-audit-E, verdict MISSING): test_session_ops_conv_boundary, test_session_ops_pool_boundary,
test_session_ops_resize_boundary, test_session_ops_extra_boundary, test_session_ops_rest_boundary,
test_sequential_3d_infer (Session.flip), test_nn_scatter_boundary, test_ops_per_step_boundary, test_nn_recurrent_boundary
(Session.lstm lengths), test_nn_qkv_boundary and test_scatter_nd_nms_boundary. The old tests are at 216b2387dc
(bindings/mojolearn/tests/<file>.py); each check takes the old `match=` words. The Session is the member of
core/schema/nn_session.json made by name; a tensor is the id `tensor` / `ids` / `state` answers (its array block
the data), and every operation takes its tensors as ids by name (autograd/session_member.mojo, admission
autograd/session_op_admit.mojo). Driven through checks/native_tests/parity_c_common.mojo.

  check_conv               conv1d / 2d / 3d / transpose shapes, the square / tuple spellings' same bytes, 14 refusals
  check_pool               pool shapes and admission (an ids x refused), max_pool2d / adaptive_max_pool1d
                           return_indices values and indices by hand, 11 refusals
  check_resize_pad         interpolate / shuffle / pad shapes, pad's positional value == mode='constant' and the
                           literal, reflect / replicate values, bicubic / trilinear / antialias of a constant, 5-D
                           'nearest' values by hand, the interpolate refusals
  check_extra              sequence_mask / topk / gather / logsumexp / cross_entropy shapes and kinds, the refusals
  check_rest               norms / prelu / mish / attention (a value that is not the key) / positional encoding /
                           losses shapes, smooth_l1 'none' and kl_div log_target values, the refusals
  check_flip_scatter       Session.flip refusals; scatter / segment shapes and refusals; non_max_suppression and
                           ScatterND refusals; attention refusals; lstm lengths and h_0 refusals; per-step loss
                           weights

Light: tensors of at most 2 x 8 x 6 x 6; serial (one Session per check).
"""
from std.math import nan, inf
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_new, pb_free, has_words, shown, f64s
from native.parity_c_common import (
    Block, pc_call, call0, call0_refusal, field_values, kw_int, kw_float, kw_text, kw_bool, put_ints, put_floats,
    ints1, ints2, ints3, ints4, refused_with, accepted, all_finite, same64, same_ints, shown_ints, container_ints,
)
from native.parity_b_common import ResultArray


def s_new() raises -> Int:
    var kw = kw_bool("record", True)
    kw.put_text("numeric_mode", "identical")
    return pb_new(String("Session"), kw)


def _count(shape: List[Int]) -> Int:
    var n = 1
    for k in range(len(shape)):  # small-loop(a tensor's rank)
        n *= shape[k]
    return n


def _result(fields: List[ResultArray]) raises -> Int:
    require(len(fields) > 0, "the operation answered no tensor")
    return Int(f64s(fields[0])[0])


def _column(shape: List[Int]) -> List[Int]:
    """lane w642 (PyTorch alignment N5): a rank-1 host array is now an (n,) tensor, as torch.tensor; these checks were
    written when it was an (n, 1) column, so a rank-1 shape here is sent as that column and every check keeps what it
    tested. The (n,) reading has its own verify lanes (verify_lanes.d/nn_session_torch.json)."""
    if len(shape) != 1:
        return shape.copy()
    var col: List[Int] = [shape[0], 1]
    return col^


def s_tensor(s: Int, values: List[Float32], shape: List[Int]) raises -> Int:
    var block = Block()
    block.f32(values, _column(shape))
    var none = List[Float32]()
    return _result(pc_call(s, String("tensor"), none, 0, 0, 0, Kw(), block))


def s_fill(s: Int, shape: List[Int], v: Float32) raises -> Int:
    return s_tensor(s, List[Float32](length=_count(shape), fill=v), shape)


def s_ramp(s: Int, shape: List[Int]) raises -> Int:
    var n = _count(shape)
    var values = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture)
        values[i] = Float32(i % 7) * Float32(0.25) - Float32(0.5)
    return s_tensor(s, values, shape)


def s_ids(s: Int, values: List[Int], shape: List[Int]) raises -> Int:
    var block = Block()
    block.i64(values, _column(shape))
    var none = List[Float32]()
    return _result(pc_call(s, String("ids"), none, 0, 0, 0, Kw(), block))


def s_state(s: Int, values: List[Float32], shape: List[Int]) raises -> Int:
    var block = Block()
    block.f32(values, _column(shape))
    var none = List[Float32]()
    return _result(pc_call(s, String("state"), none, 0, 0, 0, Kw(), block))


def s_op(s: Int, method: String, kw: Kw) raises -> Int:
    return _result(call0(s, method, kw))


def s_refusal(s: Int, method: String, kw: Kw) raises -> String:
    return call0_refusal(s, method, kw)


def s_shape(s: Int, h: Int) raises -> List[Int]:
    return container_ints(call0(s, String("shape"), kw_int("h", h)), String("shape"))


def s_numpy(s: Int, h: Int) raises -> List[Float64]:
    return field_values(call0(s, String("numpy"), kw_int("h", h)), String("array"))


def _t(key: String, h: Int) -> Kw:
    return kw_int(key, h)


def _xw(x: Int, w: Int) -> Kw:
    var k = kw_int("input",x)
    k.put_int("weight", w)
    return k^


def _shape_is(s: Int, h: Int, want: List[Int], what: String) raises:
    var got = s_shape(s, h)
    require(same_ints(got, want), what + ": shape " + shown_ints(got) + ", want " + shown_ints(want))


def check_conv() raises:
    """test_session_ops_conv_boundary test_shapes and test_refusals_in_words (the parameter names are the Python
    signature; the program save / load row is in checks-c-RESULT.md)."""
    var s = s_new()
    try:
        var k = _xw(s_ramp(s, ints3(2, 4, 7)), s_ramp(s, ints3(4, 2, 3)))
        k.put_int("bias", s_ramp(s, ints1(4)))
        k.put_int("stride", 2)
        k.put_int("padding", 2)
        k.put_int("dilation", 2)
        k.put_int("groups", 2)
        _shape_is(s, s_op(s, "conv1d", k), ints3(2, 4, 4), "conv1d grouped dilated")
        var same = _xw(s_ramp(s, ints3(2, 3, 8)), s_ramp(s, ints3(4, 3, 3)))
        same.put_text("padding", "same")
        _shape_is(s, s_op(s, "conv1d", same), ints3(2, 4, 8), "conv1d 'same'")
        var valid = _xw(s_ramp(s, ints3(2, 3, 8)), s_ramp(s, ints3(4, 3, 3)))
        valid.put_text("padding", "valid")
        _shape_is(s, s_op(s, "conv1d", valid), ints3(2, 4, 6), "conv1d 'valid'")
        var c2 = _xw(s_ramp(s, ints4(1, 2, 5, 6)), s_ramp(s, ints4(3, 2, 2, 3)))
        put_ints(c2, "stride", ints2(1, 2))
        put_ints(c2, "padding", ints2(2, 0))
        put_ints(c2, "dilation", ints2(2, 1))
        _shape_is(s, s_op(s, "conv2d", c2), ints4(1, 3, 7, 2), "conv2d per-axis")
        var x5 = s_fill(s, ints4(1, 2, 5, 5), Float32(0.25))
        var w3 = s_ramp(s, ints4(3, 2, 3, 3))
        var a = _xw(x5, w3)
        a.put_int("stride", 2)
        a.put_int("padding", 1)
        var b = _xw(x5, w3)
        put_ints(b, "stride", ints2(2, 2))
        put_ints(b, "padding", ints2(1, 1))
        put_ints(b, "dilation", ints2(1, 1))
        require(same64(s_numpy(s, s_op(s, "conv2d", a)), s_numpy(s, s_op(s, "conv2d", b))),
                "conv2d's square and tuple spellings give other bytes")
        var x1 = s_ramp(s, ints3(1, 2, 4))
        var w1 = s_ramp(s, ints3(2, 2, 3))
        var r = _xw(x1, w1)
        r.put_int("dilation", 2)
        refused_with(s_refusal(s, "conv1d", r), "conv1d: the dilated kernel (5) is larger than the padded input (4)",
                     "conv1d dilation 2")
        r = _xw(x1, w1)
        put_ints(r, "stride", ints2(1, 1))
        refused_with(s_refusal(s, "conv1d", r), "conv1d: stride must be an integer or a tuple of 1 integers, got 2",
                     "conv1d stride (1, 1)")
        r = _xw(x1, w1)
        r.put_text("padding", "full")
        refused_with(s_refusal(s, "conv1d", r),
                     "conv1d: padding must be an integer, a tuple of integers, 'valid' or 'same'", "conv1d 'full'")
        r = _xw(x1, w1)
        r.put_text("padding", "same")
        r.put_int("stride", 2)
        refused_with(s_refusal(s, "conv1d", r), "padding='same' needs stride 1", "conv1d 'same' stride 2")
        r = _xw(s_ramp(s, ints3(1, 2, 6)), s_ramp(s, ints3(2, 2, 2)))
        r.put_text("padding", "same")
        refused_with(s_refusal(s, "conv1d", r), "padding='same' needs dilation * (kernel_size - 1) even",
                     "conv1d 'same' even kernel")
        r = _xw(x1, w1)
        r.put_float("stride", 1.5)
        refused_with(s_refusal(s, "conv1d", r), "stride must be an integer", "conv1d stride 1.5")
        r = _xw(s_ramp(s, ints4(1, 2, 4, 4)), s_ramp(s, ints4(2, 2, 2, 2)))
        r.put_int("dilation", 0)
        refused_with(s_refusal(s, "conv2d", r), "dilation must be >= 1", "conv2d dilation 0")
        var five: List[Int] = [1, 3, 2, 2, 2]
        var wfive: List[Int] = [2, 1, 1, 1, 1]
        r = _xw(s_ramp(s, five), s_ramp(s, wfive))
        r.put_int("groups", 2)
        refused_with(s_refusal(s, "conv3d", r), "with groups (2) dividing C (3)", "conv3d groups 2 on 3")
        r = _xw(s_ramp(s, ints4(1, 2, 4, 4)), s_ramp(s, ints4(3, 2, 2, 2)))
        refused_with(s_refusal(s, "conv3d", r), "conv3d takes x (N, C, D, H, W)", "conv3d on a 4-D x")
        r = _xw(x1, w1)
        r.put_int("bias", s_ramp(s, ints1(3)))
        refused_with(s_refusal(s, "conv1d", r), "the bias needs one value per output channel (2)", "conv1d bias 3")
        r = _xw(x1, w1)
        r.put_int("stride", 2)
        r.put_int("output_padding", 2)
        refused_with(s_refusal(s, "conv_transpose1d", r), "output_padding must be smaller than stride",
                     "conv_transpose1d output_padding")
        r = _xw(s_ramp(s, ints4(1, 2, 3, 3)), s_ramp(s, ints4(3, 2, 2, 2)))
        refused_with(s_refusal(s, "conv_transpose2d", r), "the weight's first dimension must be x's channels",
                     "conv_transpose2d weight")
        var x3: List[Int] = [1, 2, 2, 2, 2]
        r = _xw(s_ramp(s, x3), s_ramp(s, List[Int](length=5, fill=2)))
        r.put_int("stride", 2)
        put_ints(r, "output_padding", ints3(0, 2, 0))
        refused_with(s_refusal(s, "conv_transpose3d", r), "output_padding must be smaller than stride",
                     "conv_transpose3d output_padding")
        r = _xw(s_ramp(s, ints4(1, 2, 3, 3)), s_ramp(s, ints4(2, 2, 2, 2)))
        refused_with(s_refusal(s, "conv_transpose3d", r), "conv_transpose3d takes x (N, C, D, H, W)",
                     "conv_transpose3d on a 4-D x")
    finally:
        pb_free(s)


def _pool(x: Int, kernel: Int) -> Kw:
    var k = kw_int("input",x)
    k.put_int("kernel_size", kernel)
    return k^


def check_pool() raises:
    """test_session_ops_pool_boundary test_shapes_and_admission and test_refusals_in_words (the defaults row is the
    Python signature; the adaptive sizes holding None are the Python tuple form)."""
    var s = s_new()
    try:
        var x1 = s_fill(s, ints3(2, 3, 7), Float32(1))
        var x2 = s_fill(s, ints4(1, 2, 5, 6), Float32(1))
        var five: List[Int] = [1, 2, 3, 4, 4]
        var x3 = s_fill(s, five, Float32(1))
        var k = _pool(x1, 2)
        k.put_int("stride", 2)
        k.put_int("padding", 1)
        k.put_int("dilation", 2)
        k.put_bool("ceil_mode", True)
        _shape_is(s, s_op(s, "max_pool1d", k), ints3(2, 3, 4), "max_pool1d")
        k = _pool(x1, 3)
        k.put_int("stride", 2)
        k.put_int("padding", 1)
        k.put_bool("count_include_pad", False)
        _shape_is(s, s_op(s, "avg_pool1d", k), ints3(2, 3, 4), "avg_pool1d")
        k = kw_int("input",x2)
        put_ints(k, "kernel_size", ints2(3, 2))
        put_ints(k, "stride", ints2(2, 1))
        put_ints(k, "padding", ints2(1, 1))
        put_ints(k, "dilation", ints2(1, 2))
        _shape_is(s, s_op(s, "max_pool2d", k), ints4(1, 2, 3, 6), "max_pool2d per-axis")
        _shape_is(s, s_op(s, "max_pool2d", _pool(x2, 2)), ints4(1, 2, 2, 3), "max_pool2d(2)")
        k = _pool(x2, 2)
        k.put_int("divisor_override", 3)
        _shape_is(s, s_op(s, "avg_pool2d", k), ints4(1, 2, 2, 3), "avg_pool2d divisor_override")
        k = _pool(x3, 2)
        put_ints(k, "stride", ints3(1, 2, 2))
        put_ints(k, "padding", ints3(1, 1, 0))
        k.put_bool("ceil_mode", True)
        var w5: List[Int] = [1, 2, 4, 3, 2]
        _shape_is(s, s_op(s, "max_pool3d", k), w5, "max_pool3d")
        k = kw_int("input",x3)
        put_ints(k, "kernel_size", ints3(1, 2, 2))
        var w6: List[Int] = [1, 2, 3, 2, 2]
        _shape_is(s, s_op(s, "avg_pool3d", k), w6, "avg_pool3d")
        var a = kw_int("input",x1)
        a.put_int("output_size", 3)
        _shape_is(s, s_op(s, "adaptive_avg_pool1d", a), ints3(2, 3, 3), "adaptive_avg_pool1d(3)")
        a = kw_int("input",x1)
        a.put_int("output_size", 4)
        _shape_is(s, s_op(s, "adaptive_max_pool1d", a), ints3(2, 3, 4), "adaptive_max_pool1d(4)")
        a = kw_int("input",x2)
        a.put_int("output_size", 1)
        _shape_is(s, s_op(s, "adaptive_max_pool2d", a), ints4(1, 2, 1, 1), "adaptive_max_pool2d(1)")
        var ids = s_ids(s, List[Int](length=42, fill=0), ints3(2, 3, 7))
        refused_with(s_refusal(s, "max_pool1d", _pool(ids, 2)), "max_pool1d: x must be a floating-point tensor",
                     "max_pool1d of ids")
        var p1 = s_fill(s, ints3(1, 1, 7), Float32(1))
        var p2 = s_fill(s, ints4(1, 1, 4, 4), Float32(1))
        var q3: List[Int] = [1, 1, 2, 4, 4]
        var p3 = s_fill(s, q3, Float32(1))
        # return_indices (torch's): the values and an ids tensor of each maximum's flat index in its (N, C) plane.
        # The ramp (i % 7) / 4 - 1/2 as a 4 x 4 plane: rows [-.5 -.25 0 .25] [.5 .75 1 -.5] [-.25 0 .25 .5]
        # [.75 1 -.5 -.25]; the 2 x 2 windows' maxima .75 at 5, 1 at 6, 1 at 13, .5 at 11
        k = _pool(s_ramp(s, ints4(1, 1, 4, 4)), 2)
        k.put_bool("return_indices", True)
        var mp = call0(s, "max_pool2d", k)
        var mp_v: List[Float64] = [0.75, 1.0, 1.0, 0.5]
        var mp_i: List[Float64] = [5.0, 6.0, 13.0, 11.0]
        require(same64(s_numpy(s, Int(field_values(mp, "result")[0])), mp_v), "max_pool2d return_indices values")
        require(same64(s_numpy(s, Int(field_values(mp, "indices")[0])), mp_i), "max_pool2d return_indices indices")
        # (1, 1, 7) ramp [-.5 -.25 0 .25 .5 .75 1], output 2: torch's windows [0, 4) and [3, 7): .25 at 3, 1 at 6
        a = kw_int("input",s_ramp(s, ints3(1, 1, 7)))
        a.put_int("output_size", 2)
        a.put_bool("return_indices", True)
        var ap = call0(s, "adaptive_max_pool1d", a)
        var ap_v: List[Float64] = [0.25, 1.0]
        var ap_i: List[Float64] = [3.0, 6.0]
        require(same64(s_numpy(s, Int(field_values(ap, "result")[0])), ap_v),
                "adaptive_max_pool1d return_indices values")
        require(same64(s_numpy(s, Int(field_values(ap, "indices")[0])), ap_i),
                "adaptive_max_pool1d return_indices indices")
        k = kw_int("input",p2)
        put_ints(k, "kernel_size", ints3(2, 2, 2))
        refused_with(s_refusal(s, "max_pool2d", k), "kernel_size must be an integer or a tuple of 2 integers, got 3 "
                     + "values", "max_pool2d kernel (2, 2, 2)")
        k = kw_int("input",p1)
        k.put_float("kernel_size", 2.5)
        refused_with(s_refusal(s, "avg_pool1d", k), "kernel_size must be an integer", "avg_pool1d 2.5")
        k = _pool(p3, 2)
        k.put_int("stride", 0)
        refused_with(s_refusal(s, "max_pool3d", k), "stride must be >= 1", "max_pool3d stride 0")
        k = _pool(p1, 3)
        k.put_int("padding", 2)
        refused_with(s_refusal(s, "max_pool1d", k), "padding must be non-negative and at most half of kernel_size "
                     + "(padding 2, kernel_size 3)", "max_pool1d padding 2")
        refused_with(s_refusal(s, "avg_pool1d", _pool(p1, 9)), "the window does not fit the padded input",
                     "avg_pool1d(9) on 7")
        k = _pool(p2, 2)
        k.put_int("divisor_override", 0)
        refused_with(s_refusal(s, "avg_pool2d", k), "divisor_override must be >= 1", "divisor_override 0")
        refused_with(s_refusal(s, "max_pool1d", _pool(p2, 2)), "max_pool1d: x must be (N, C, L), got a tensor of 4 "
                     + "dimensions", "max_pool1d of a 4-D x")
        refused_with(s_refusal(s, "avg_pool3d", _pool(p2, 2)), "avg_pool3d: x must be (N, C, D, H, W)",
                     "avg_pool3d of a 4-D x")
        a = kw_int("input",p2)
        a.put_int("output_size", 0)
        refused_with(s_refusal(s, "adaptive_avg_pool2d", a), "output_size must be >= 1", "adaptive_avg_pool2d(0)")
        a = kw_int("input",p3)
        put_ints(a, "output_size", ints2(1, 1))
        refused_with(s_refusal(s, "adaptive_avg_pool3d", a),
                     "output_size must be an integer or a tuple of 3 integers or None", "adaptive_avg_pool3d((1, 1))")
    finally:
        pb_free(s)


def check_resize_pad() raises:
    """test_session_ops_resize_boundary test_shapes, test_pad_constant_unchanged, test_reflect_and_replicate_values
    and test_refusals_in_words (the rows its listing shows)."""
    var s = s_new()
    try:
        var x = s_ramp(s, ints4(1, 2, 3, 4))
        var z = s_ramp(s, ints3(1, 2, 5))
        var k = kw_int("input",x)
        k.put_int("scale_factor", 2)
        _shape_is(s, s_op(s, "interpolate", k), ints4(1, 2, 6, 8), "interpolate x2")
        k = kw_int("input",x)
        put_floats(k, "scale_factor", _f2(2.0, 1.5))
        k.put_text("mode", "bilinear")
        _shape_is(s, s_op(s, "interpolate", k), ints4(1, 2, 6, 6), "interpolate (2, 1.5) bilinear")
        k = kw_int("input",x)
        k.put_int("size", 5)
        k.put_text("mode", "bilinear")
        k.put_bool("align_corners", True)
        _shape_is(s, s_op(s, "interpolate", k), ints4(1, 2, 5, 5), "interpolate size 5")
        k = kw_int("input",z)
        put_ints(k, "size", ints1(7))
        k.put_text("mode", "linear")
        _shape_is(s, s_op(s, "interpolate", k), ints3(1, 2, 7), "interpolate linear (7,)")
        var e = kw_int("input",s_fill(s, ints4(1, 8, 2, 3), Float32(1)))
        e.put_int("upscale_factor", 2)
        _shape_is(s, s_op(s, "pixel_shuffle", e), ints4(1, 2, 4, 6), "pixel_shuffle(2)")
        var u = kw_int("input",x)
        u.put_int("downscale_factor", 1)
        _shape_is(s, s_op(s, "pixel_unshuffle", u), ints4(1, 2, 3, 4), "pixel_unshuffle(1)")
        # lane w642 (N5): torch's (before, after) pairs from the last axis (the same paddings as the ONNX words before)
        var pr: List[Int] = [2, 1, 1, 2]
        var p = kw_int("input", x)
        put_ints(p, "pad", pr)
        p.put_text("mode", "reflect")
        _shape_is(s, s_op(s, "pad", p), ints4(1, 2, 6, 7), "pad reflect")
        var pz: List[Int] = [3, 9]
        p = kw_int("input", z)
        put_ints(p, "pad", pz)
        p.put_text("mode", "replicate")
        _shape_is(s, s_op(s, "pad", p), ints3(1, 2, 17), "pad replicate")
        var data = List[Float32](length=6, fill=Float32(0))
        for i in range(6):  # small-loop(fixture)
            data[i] = Float32(i)
        var t = s_tensor(s, data, ints2(2, 3))
        var a = kw_int("input", t)
        put_ints(a, "pad", ints4(0, 2, 1, 0))
        a.put_float("value", -1.5)
        var b = kw_int("input", t)
        put_ints(b, "pad", ints4(0, 2, 1, 0))
        b.put_float("value", -1.5)
        b.put_text("mode", "constant")
        var pa = s_numpy(s, s_op(s, "pad", a))
        require(same64(pa, s_numpy(s, s_op(s, "pad", b))), "pad's value and mode='constant' differ")
        var lit: List[Float64] = [-1.5, -1.5, -1.5, -1.5, -1.5, 0.0, 1.0, 2.0, -1.5, -1.5, 3.0, 4.0, 5.0, -1.5, -1.5]
        require(same64(pa, lit), "pad((1, 0), (0, 2), -1.5) is not the literal: " + shown(pa))
        var four = List[Float32](length=4, fill=Float32(0))
        for i in range(4):  # small-loop(fixture)
            four[i] = Float32(i)
        var q = s_tensor(s, four, ints3(1, 1, 4))
        var qp: List[Int] = [2, 1]
        var rf = kw_int("input", q)
        put_ints(rf, "pad", qp)
        rf.put_text("mode", "reflect")
        var want_r: List[Float64] = [2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0]
        require(same64(s_numpy(s, s_op(s, "pad", rf)), want_r), "pad reflect values")
        var rp = kw_int("input", q)
        put_ints(rp, "pad", qp)
        rp.put_text("mode", "replicate")
        var want_p: List[Float64] = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0]
        require(same64(s_numpy(s, s_op(s, "pad", rp)), want_p), "pad replicate values")
        var xs = s_fill(s, ints4(1, 2, 2, 3), Float32(1))
        var zs = s_fill(s, ints3(1, 2, 3), Float32(1))
        var v5: List[Int] = [1, 1, 2, 2, 2]
        var vs = s_fill(s, v5, Float32(1))
        refused_with(s_refusal(s, "interpolate", kw_int("input",xs)), "give exactly one of size or scale_factor",
                     "interpolate()")
        k = kw_int("input",xs)
        k.put_int("size", 4)
        k.put_int("scale_factor", 2)
        refused_with(s_refusal(s, "interpolate", k), "give exactly one of size or scale_factor", "size and scale")
        # 'bicubic' (4-D) and 'trilinear' (5-D) resample: a constant input stays that constant (every filter's
        # weights sum to 1), in torch's output shapes
        k = kw_int("input",xs)
        k.put_int("scale_factor", 2)
        k.put_text("mode", "bicubic")
        var bc = s_op(s, "interpolate", k)
        _shape_is(s, bc, ints4(1, 2, 4, 6), "interpolate bicubic x2")
        require(same64(s_numpy(s, bc), List[Float64](length=48, fill=1.0)), "interpolate bicubic of ones")
        k = kw_int("input",vs)
        k.put_int("scale_factor", 2)
        k.put_text("mode", "trilinear")
        var tl = s_op(s, "interpolate", k)
        var w5t: List[Int] = [1, 1, 4, 4, 4]
        _shape_is(s, tl, w5t, "interpolate trilinear x2")
        require(same64(s_numpy(s, tl), List[Float64](length=64, fill=1.0)), "interpolate trilinear of ones")
        k = kw_int("input",xs)
        k.put_int("scale_factor", 2)
        k.put_text("mode", "cubic")
        refused_with(s_refusal(s, "interpolate", k), "unknown mode 'cubic'", "interpolate mode cubic")
        k = kw_int("input",xs)
        k.put_int("scale_factor", 2)
        k.put_bool("align_corners", False)
        refused_with(s_refusal(s, "interpolate", k), "align_corners can only be set with mode 'linear' or 'bilinear'",
                     "align_corners with nearest")
        k = kw_int("input",xs)
        k.put_float("scale_factor", 0.5)
        k.put_text("mode", "bilinear")
        k.put_bool("antialias", True)
        # torch's antialiased bilinear halving of (2, 3): one output each, the triangle weights normalized (height
        # 0.75 / 1.5 twice, width 0.75, 0.75, 0.25 over 1.75), so a constant 1 stays 1 to float32 rounding
        var aa = s_op(s, "interpolate", k)
        _shape_is(s, aa, ints4(1, 2, 1, 1), "interpolate antialias bilinear 0.5")
        var aav = s_numpy(s, aa)
        for i in range(len(aav)):  # small-loop(2 values)
            require(abs(aav[i] - 1.0) <= 1.0e-6, "interpolate antialias of ones: " + shown(aav))
        k = kw_int("input",xs)
        k.put_int("size", 4)
        k.put_bool("recompute_scale_factor", True)
        refused_with(s_refusal(s, "interpolate", k), "recompute_scale_factor needs scale_factor, not size",
                     "recompute_scale_factor with size")
        k = kw_int("input",xs)
        k.put_int("scale_factor", -2)
        refused_with(s_refusal(s, "interpolate", k), "scale_factor must be positive", "scale_factor -2")
        k = kw_int("input",xs)
        k.put_int("scale_factor", 2)
        k.put_text("mode", "linear")
        refused_with(s_refusal(s, "interpolate", k), "mode 'linear' needs a 3-D input (N, C, L)", "linear on 4-D")
        k = kw_int("input",zs)
        k.put_int("scale_factor", 2)
        k.put_text("mode", "bilinear")
        refused_with(s_refusal(s, "interpolate", k), "mode 'bilinear' needs a 4-D input (N, C, H, W)",
                     "bilinear on 3-D")
        # 'nearest' of a 5-D input (torch's): each output voxel reads input floor(o * in / out) along every axis.
        # The (1, 1, 2, 2, 2) ramp [-.5 -.25 0 .25 .5 .75 1 -.5] doubled: out[d, h, w] = in[d / 2, h / 2, w / 2];
        # size (2, 4, 4) keeps the depth: out[d, h, w] = in[d, h / 2, w / 2]
        var r5: List[Int] = [1, 1, 2, 2, 2]
        var ramp5 = s_ramp(s, r5)
        var rv5 = s_numpy(s, ramp5)
        k = kw_int("input",ramp5)
        k.put_int("scale_factor", 2)
        var n5 = s_op(s, "interpolate", k)
        _shape_is(s, n5, w5t, "interpolate nearest of a 5-D input x2")
        var want5 = List[Float64](length=64, fill=0.0)
        for o in range(64):  # small-loop(64 outputs)
            want5[o] = rv5[((o // 16) // 2) * 4 + (((o // 4) % 4) // 2) * 2 + (o % 4) // 2]
        require(same64(s_numpy(s, n5), want5), "interpolate nearest 5-D x2 values: " + shown(s_numpy(s, n5)))
        k = kw_int("input",ramp5)
        put_ints(k, "size", ints3(2, 4, 4))
        var n5s = s_op(s, "interpolate", k)
        var w5s: List[Int] = [1, 1, 2, 4, 4]
        _shape_is(s, n5s, w5s, "interpolate nearest of a 5-D input, size (2, 4, 4)")
        var want5s = List[Float64](length=32, fill=0.0)
        for o in range(32):  # small-loop(32 outputs)
            want5s[o] = rv5[(o // 16) * 4 + (((o // 4) % 4) // 2) * 2 + (o % 4) // 2]
        require(same64(s_numpy(s, n5s), want5s), "interpolate nearest 5-D size (2, 4, 4) values: "
                + shown(s_numpy(s, n5s)))
        k = kw_int("input",vs)
        k.put_int("scale_factor", 2)
        k.put_text("mode", "bilinear")
        refused_with(s_refusal(s, "interpolate", k), "use 'trilinear' for (N, C, D, H, W)", "bilinear on 5-D")
        k = kw_int("input",xs)
        put_ints(k, "size", ints1(4))
        refused_with(s_refusal(s, "interpolate", k), "size must have 2 values for a 4-D input, got 1", "size (4,)")
    finally:
        pb_free(s)


def _f2(a: Float64, b: Float64) -> List[Float64]:
    var out: List[Float64] = [a, b]
    return out^


def check_extra() raises:
    """test_session_ops_extra_boundary test_shapes_and_kinds and test_refusals_in_words (a NumPy array as gather's
    index is the Python form)."""
    var s = s_new()
    try:
        var lens = s_tensor(s, _f32_3(2.0, 0.0, 3.0), ints1(3))
        var m = kw_int("lengths", lens)
        m.put_int("max_length", 4)
        _shape_is(s, s_op(s, "sequence_mask", m), ints2(3, 4), "sequence_mask")
        var data = List[Float32](length=24, fill=Float32(0))
        for i in range(24):  # small-loop(fixture)
            data[i] = Float32(i)
        var x = s_tensor(s, data, ints3(2, 3, 4))
        var tk = kw_int("input",x)
        tk.put_int("k", 2)
        tk.put_int("axis", 1)
        var top = call0(s, String("topk"), tk)
        require(len(top) >= 2, "topk answered " + String(len(top)) + " tensors")
        var values = Int(f64s(top[0])[0])
        var indices = Int(f64s(top[1])[0])
        _shape_is(s, values, ints3(2, 2, 4), "topk values")
        var g = kw_int("input",x)
        g.put_int("axis", 1)
        g.put_int("index", indices)
        require(same64(s_numpy(s, s_op(s, "gather", g)), s_numpy(s, values)), "gather of topk's indices")
        var l = kw_int("input",x)
        l.put_int("axis", 2)
        _shape_is(s, s_op(s, "logsumexp", l), ints2(2, 3), "logsumexp axis 2")
        l = kw_int("input",x)
        l.put_int("axis", 0)
        l.put_bool("keepdims", True)
        _shape_is(s, s_op(s, "logsumexp", l), ints3(1, 3, 4), "logsumexp keepdims")
        var zz = s_fill(s, ints2(3, 4), Float32(0))
        var tt = s_fill(s, ints2(3, 4), Float32(0.25))
        # torch's names (input, target) since lane w601
        var ce = kw_int("input", zz)
        ce.put_int("target", tt)
        ce.put_bool("probabilities", True)
        require(len(s_numpy(s, s_op(s, "cross_entropy", ce))) == 1, "a soft cross_entropy is not one value")
        var ce2 = kw_int("input", zz)
        ce2.put_int("target", tt)
        require(s_refusal(s, "cross_entropy", ce2).byte_length() > 0, "a distribution taken as class codes")
        var codes = s_tensor(s, _f32_3(0.0, 1.0, 3.0), ints2(3, 1))
        var ce3 = kw_int("input", zz)
        ce3.put_int("target", codes)
        require(len(s_numpy(s, s_op(s, "cross_entropy", ce3))) == 1, "cross_entropy of codes is not one value")
        var ce4 = kw_int("input", zz)
        ce4.put_int("target", codes)
        ce4.put_bool("probabilities", True)
        refused_with(s_refusal(s, "cross_entropy", ce4), "a target distribution must have the logits' shape",
                     "codes as a distribution")
        var x2 = s_fill(s, ints2(2, 3), Float32(1))
        var t4 = kw_int("input",x2)
        t4.put_int("k", 4)
        refused_with(s_refusal(s, "topk", t4), "topk: k must be in [1, 3]", "topk k 4")
        var gf = kw_int("input",x2)
        gf.put_int("axis", 1)
        gf.put_int("index", s_fill(s, ints2(2, 3), Float32(0)))
        refused_with(s_refusal(s, "gather", gf), "gather: index must be an integer tensor made with Session.ids",
                     "gather of a float index")
        var gi = kw_int("input",x2)
        gi.put_int("axis", 1)
        var bad: List[Int] = [0, 3, 1, 2]
        gi.put_int("index", s_ids(s, bad, ints2(2, 2)))
        refused_with(s_refusal(s, "gather", gi), "gather: index 3 at position 1 is outside [0, 3)", "gather index 3")
        var gs = kw_int("input",x2)
        gs.put_int("axis", 1)
        gs.put_int("index", s_ids(s, List[Int](length=6, fill=0), ints2(3, 2)))
        refused_with(s_refusal(s, "gather", gs), "gather: index must have x's size on every dimension except axis",
                     "gather index (3, 2)")
        var sm = kw_int("lengths", s_ids(s, ints2(1, 2), ints1(2)))
        sm.put_int("max_length", 3)
        refused_with(s_refusal(s, "sequence_mask", sm), "sequence_mask: lengths must be a floating-point tensor",
                     "sequence_mask of ids")
        var sz = kw_int("lengths", s_fill(s, ints2(2, 1), Float32(1)))
        sz.put_int("max_length", 0)
        refused_with(s_refusal(s, "sequence_mask", sz), "sequence_mask: max_length must be an integer in [1, 2^24)",
                     "max_length 0")
        var la = kw_int("input",x2)
        put_ints(la, "axis", ints2(0, 1))
        refused_with(s_refusal(s, "logsumexp", la), "logsumexp: axis must be one integer", "logsumexp (0, 1)")
        var lr = kw_int("input",x2)
        lr.put_int("axis", 2)
        refused_with(s_refusal(s, "logsumexp", lr), "axis 2 is out of range", "logsumexp axis 2")
    finally:
        pb_free(s)


def _f32_3(a: Float64, b: Float64, c: Float64) -> List[Float32]:
    var out: List[Float32] = [Float32(a), Float32(b), Float32(c)]
    return out^


def check_rest() raises:
    """test_session_ops_rest_boundary test_shapes and test_refusals_in_words (the rows its listing shows; the
    multihead_attention pair-of-weights row is the Python tuple form)."""
    var s = s_new()
    try:
        var x = s_ramp(s, ints3(2, 4, 3))
        var w = s_fill(s, ints1(4), Float32(1))
        var b = s_fill(s, ints1(4), Float32(0))
        var rm = s_state(s, List[Float32](length=4, fill=Float32(0)), ints1(4))
        var rv = s_state(s, List[Float32](length=4, fill=Float32(1)), ints1(4))
        var bn = kw_int("input", x)
        bn.put_int("running_mean", rm)
        bn.put_int("running_var", rv)
        bn.put_int("weight", w)
        bn.put_int("bias", b)
        bn.put_bool("training", True)
        _shape_is(s, s_op(s, "batch_norm", bn), ints3(2, 4, 3), "batch_norm training")
        var gn = kw_int("input", x)
        gn.put_int("num_groups", 2)
        gn.put_int("weight", w)
        gn.put_int("bias", b)
        _shape_is(s, s_op(s, "group_norm", gn), ints3(2, 4, 3), "group_norm")
        _shape_is(s, s_op(s, "instance_norm", kw_int("input", x)), ints3(2, 4, 3), "instance_norm")
        var pr = kw_int("input", x)
        pr.put_int("weight", w)
        _shape_is(s, s_op(s, "prelu", pr), ints3(2, 4, 3), "prelu")
        _shape_is(s, s_op(s, "mish", kw_int("input", x)), ints3(2, 4, 3), "mish")
        var q = s_ramp(s, ints3(2, 5, 4))
        _shape_is(s, s_op(s, "positional_encoding", kw_int("input",q)), ints3(2, 5, 4), "positional_encoding")
        var p = s_fill(s, ints2(3, 4), Float32(0))
        var t = s_fill(s, ints2(3, 4), Float32(1))
        var sl = kw_int("input", p)
        sl.put_int("target", t)
        require(len(s_numpy(s, s_op(s, "smooth_l1_loss", sl))) == 1, "smooth_l1_loss is not one value")
        var kd = kw_int("input", p)
        kd.put_int("target", t)
        require(len(s_numpy(s, s_op(s, "kl_div", kd))) == 1, "kl_div is not one value")
        var nl = kw_int("input", p)
        nl.put_int("target", s_ids(s, ints3(0, 3, 1), ints1(3)))
        require(len(s_numpy(s, s_op(s, "nll_loss", nl))) == 1, "nll_loss is not one value")
        var m = s_fill(s, ints1(4), Float32(0))
        var v = s_fill(s, ints1(4), Float32(1))
        var r = kw_int("input", x)
        r.put_int("running_mean", m)
        r.put_int("running_var", v)
        r.put_int("weight", w)
        refused_with(s_refusal(s, "batch_norm", r), "weight and bias must be given together", "weight without bias")
        # running_mean and running_var are required positional arguments that may be None (torch's
        # F.batch_norm(input, running_mean, running_var, ...)); the old test passed the None explicitly
        r = kw_int("input", x)
        r.put_int("running_mean", m)
        r.put_none("running_var")
        r.put_bool("training", True)
        refused_with(s_refusal(s, "batch_norm", r), "running_mean and running_var must be given together",
                     "running_mean alone")
        r = kw_int("input", x)
        r.put_none("running_mean")
        r.put_none("running_var")
        refused_with(s_refusal(s, "batch_norm", r),
                     "training=False normalizes with running_mean and running_var", "eval without statistics")
        r = kw_int("input", x)
        r.put_int("running_mean", m)
        r.put_int("running_var", v)
        r.put_bool("training", True)
        refused_with(s_refusal(s, "batch_norm", r), "make them with Session.state", "statistics as tensors")
        r = kw_int("input", x)
        r.put_int("running_mean", m)
        r.put_int("running_var", v)
        r.put_none("momentum")
        refused_with(s_refusal(s, "batch_norm", r), "momentum=None", "momentum None")
        var g3 = kw_int("input", x)
        g3.put_int("num_groups", 3)
        refused_with(s_refusal(s, "group_norm", g3), "num_groups", "group_norm(3) of 4 channels")
        var p3 = kw_int("input", x)
        p3.put_int("weight", s_fill(s, ints1(3), Float32(1)))
        refused_with(s_refusal(s, "prelu", p3), "one per channel", "prelu of 3 slopes")
        var qq = s_fill(s, ints3(1, 3, 4), Float32(1))
        var kk = s_fill(s, ints3(1, 2, 4), Float32(1))
        # torch's layouts: in_proj_weight (3E, E), out_proj.weight (E, E) (lane w601)
        var w_in = s_fill(s, ints2(12, 4), Float32(0))
        var w_out = s_fill(s, ints2(4, 4), Float32(0))
        var mh = kw_int("query", qq)
        mh.put_int("key", kk)
        mh.put_int("value", qq)
        mh.put_int("num_heads", 2)
        mh.put_int("in_proj_weight", w_in)
        # in_proj_bias / out_proj_bias are required positionals that take None (torch's multihead_attention_forward
        # signature, core/schema/nn_session.json multihead_attention): the old call left them out
        mh.put_none("in_proj_bias")
        mh.put_int("out_proj_weight", w_out)
        mh.put_none("out_proj_bias")
        # key is not the query: cross-attention, whose in-projection is a pair
        refused_with(s_refusal(s, "multihead_attention", mh), "cross-attention (key is not query) takes "
                     + "in_proj_weight as a pair", "cross-attention with one in_proj_weight")
        # a value that is not the key (torch's): the key's shape, projected by the value columns
        mh = kw_int("query", qq)
        mh.put_int("key", qq)
        mh.put_int("value", s_ramp(s, ints3(1, 3, 4)))
        mh.put_int("num_heads", 2)
        mh.put_int("in_proj_weight", w_in)
        mh.put_none("in_proj_bias")
        mh.put_int("out_proj_weight", w_out)
        mh.put_none("out_proj_bias")
        _shape_is(s, s_op(s, "multihead_attention", mh), ints3(1, 3, 4), "multihead_attention value not the key")
        mh = kw_int("query", qq)
        mh.put_int("key", qq)
        mh.put_int("value", kk)
        mh.put_int("num_heads", 2)
        mh.put_int("in_proj_weight", w_in)
        mh.put_none("in_proj_bias")
        mh.put_int("out_proj_weight", w_out)
        mh.put_none("out_proj_bias")
        refused_with(s_refusal(s, "multihead_attention", mh), "value must have the key's shape (1, 3, 4)",
                     "value of another length")
        mh = kw_int("query", qq)
        mh.put_int("key", qq)
        mh.put_int("value", qq)
        mh.put_int("num_heads", 3)
        mh.put_int("in_proj_weight", w_in)
        mh.put_none("in_proj_bias")
        mh.put_int("out_proj_weight", w_out)
        mh.put_none("out_proj_bias")
        refused_with(s_refusal(s, "multihead_attention", mh), "num_heads", "num_heads 3 of 4")
        refused_with(s_refusal(s, "positional_encoding", kw_int("input",s_fill(s, ints3(1, 2, 3), Float32(1)))),
                     "d_model must be even", "positional_encoding of 3")
        var sr = kw_int("input", p)
        sr.put_int("target", t)
        sr.put_text("reduction", "none")
        # reduction='none' (torch's): one loss per element; |0 - 1| = 1 is not below beta 1, so each is 1 - 0.5
        var sl_none = s_op(s, "smooth_l1_loss", sr)
        _shape_is(s, sl_none, ints2(3, 4), "smooth_l1 none")
        require(same64(s_numpy(s, sl_none), List[Float64](length=12, fill=0.5)), "smooth_l1 none values")
        var kt = kw_int("input", p)
        kt.put_int("target", t)
        kt.put_bool("log_target", True)
        # log_target=True (torch's): exp(t) (t - x) = e (1 - 0) per element, 'mean' over the 12
        var kl_lt = s_numpy(s, s_op(s, "kl_div", kt))
        require(len(kl_lt) == 1 and abs(kl_lt[0] - 2.718281828459045) <= 1.0e-6, "kl_div log_target: " + shown(kl_lt))
    finally:
        pb_free(s)


def check_flip_scatter() raises:
    """test_sequential_3d_infer test_session_flip_refusals; test_nn_scatter_boundary test_refusals_in_words (the two
    rows not native) and test_shapes_and_admission (the float-ids and integer-data refusals; a NumPy array as ids is the
    Python form); test_scatter_nd_nms_boundary test_non_max_suppression_refusals; test_nn_qkv_boundary
    test_refusals_name_the_problem (ids q, scale=inf); test_nn_recurrent_boundary
    test_projected_lstm_rejects_invalid_length; test_ops_per_step_boundary test_weight_refusals (an ids weight)."""
    var s = s_new()
    try:
        var x = s_fill(s, ints3(2, 3, 4), Float32(0))
        var f = kw_int("input",x)
        put_ints(f, "dims", ints2(0, 0))
        refused_with(s_refusal(s, "flip", f), "twice", "flip((0, 0))")
        f = kw_int("input",x)
        put_ints(f, "dims", ints1(3))
        refused_with(s_refusal(s, "flip", f), "[-3, 3)", "flip((3,))")
        var data = s_fill(s, ints2(4, 2), Float32(1))
        var sm = kw_int("data", data)
        sm.put_int("segment_ids", s_ids(s, ints4(-1, 1, 0, 2), ints1(4)))
        sm.put_int("num_segments", 3)
        refused_with(s_refusal(s, "segment_max", sm), "segment_max: segment id -1 at position 0 is outside [0, 3)",
                     "a negative segment id")
        var sn = kw_int("data", data)
        sn.put_int("segment_ids", s_ids(s, ints4(0, 1, 0, 1), ints1(4)))
        sn.put_float("num_segments", 2.5)
        refused_with(s_refusal(s, "segment_mean", sn), "num_segments must be an integer", "num_segments 2.5")
        var ok = kw_int("data", data)
        ok.put_int("segment_ids", s_ids(s, ints4(0, 0, 1, 1), ints1(4)))
        ok.put_int("num_segments", 2)
        _shape_is(s, s_op(s, "segment_mean", ok), ints2(2, 2), "segment_mean")
        var fid = kw_int("data", data)
        fid.put_int("segment_ids", s_fill(s, ints1(4), Float32(0)))
        fid.put_int("num_segments", 2)
        require(s_refusal(s, "segment_sum", fid).byte_length() > 0, "a float tensor as segment ids accepted")
        var idata = s_ids(s, List[Int](length=8, fill=1), ints2(4, 2))
        var si = kw_int("data", idata)
        si.put_int("segment_ids", s_ids(s, ints4(0, 0, 1, 1), ints1(4)))
        si.put_int("num_segments", 2)
        refused_with(s_refusal(s, "segment_sum", si), "floating-point", "integer data")
        var boxes = s_fill(s, ints3(1, 6, 4), Float32(0))
        var scores = s_fill(s, ints3(1, 1, 6), Float32(0.5))
        var nm = kw_int("boxes", s_fill(s, ints3(1, 6, 3), Float32(1)))
        nm.put_int("scores", scores)
        nm.put_int("max_output_boxes_per_class", 3)
        refused_with(s_refusal(s, "non_max_suppression", nm), "boxes must have the shape", "boxes (1, 6, 3)")
        nm = kw_int("boxes", boxes)
        nm.put_int("scores", s_fill(s, ints3(1, 1, 5), Float32(1)))
        nm.put_int("max_output_boxes_per_class", 3)
        refused_with(s_refusal(s, "non_max_suppression", nm), "scores must have the shape", "scores (1, 1, 5)")
        nm = kw_int("boxes", boxes)
        nm.put_int("scores", scores)
        nm.put_int("max_output_boxes_per_class", 3)
        nm.put_int("center_point_box", 2)
        refused_with(s_refusal(s, "non_max_suppression", nm), "center_point_box must be 0 or 1", "center_point_box 2")
        nm = kw_int("boxes", boxes)
        nm.put_int("scores", scores)
        nm.put_int("max_output_boxes_per_class", -1)
        refused_with(s_refusal(s, "non_max_suppression", nm), "max_output_boxes_per_class must be >= 0",
                     "max_output_boxes_per_class -1")
        nm = kw_int("boxes", boxes)
        nm.put_int("scores", scores)
        nm.put_int("max_output_boxes_per_class", 3)
        nm.put_text("iou_threshold", "0.5")
        refused_with(s_refusal(s, "non_max_suppression", nm), "iou_threshold", "iou_threshold '0.5'")
        var qids = s_ids(s, List[Int](length=8, fill=0), ints3(1, 2, 4))
        var kq = s_fill(s, ints3(1, 2, 4), Float32(0.5))
        # lane w642 (N4): torch's names (query, key, value, ...)
        var at = kw_int("query", qids)
        at.put_int("key", kq)
        at.put_int("value", kq)
        refused_with(s_refusal(s, "attention", at), "floating-point", "attention of an ids q")
        at = kw_int("query", kq)
        at.put_int("key", kq)
        at.put_int("value", kq)
        at.put_float("scale", inf[DType.float64]())
        refused_with(s_refusal(s, "attention", at), "scale must be a finite number", "attention scale inf")
        at = kw_int("query", kq)
        at.put_int("key", kq)
        at.put_int("value", kq)
        at.put_float("dropout_p", 0.5)
        refused_with(s_refusal(s, "attention", at), "dropout_p must be 0.0", "attention dropout_p 0.5")
        var xs = s_fill(s, ints3(3, 2, 2), Float32(0.25))
        var wih = s_fill(s, ints2(16, 2), Float32(0.1))
        var whh = s_fill(s, ints2(16, 2), Float32(0.1))
        var whr = s_fill(s, ints2(2, 4), Float32(0.1))
        var bih = s_fill(s, ints1(16), Float32(0))  # the old test's bi, bh (required positional arguments)
        var bhh = s_fill(s, ints1(16), Float32(0))
        var bad: List[Float64] = [nan[DType.float64](), inf[DType.float64](), -inf[DType.float64](), -1.0, 0.0, 1.5,
                                  4.0]
        for c in range(len(bad)):  # small-loop(7 bad lengths)
            var ln = List[Float32](length=2, fill=Float32(3))
            ln[1] = Float32(bad[c])
            var lk = kw_int("input",xs)
            lk.put_int("weight_ih", wih)
            lk.put_int("weight_hh", whh)
            lk.put_int("bias_ih", bih)
            lk.put_int("bias_hh", bhh)
            lk.put_int("weight_hr", whr)
            lk.put_int("lengths", s_tensor(s, ln, ints1(2)))
            refused_with(s_refusal(s, "lstm", lk), "lengths", "projected lstm length " + String(bad[c]))
        var pred = s_fill(s, ints2(3, 1), Float32(0))
        var targ = s_fill(s, ints2(3, 1), Float32(1))
        # (lane w690: Session.mse_loss(input, target, ...), torch's name; Session.mse(prediction, ...) was removed)
        var wl = kw_int("input", pred)
        wl.put_int("target", targ)
        wl.put_int("weight", s_ids(s, ints3(1, 1, 1), ints2(3, 1)))
        refused_with(s_refusal(s, "mse_loss", wl), "floating-point", "an ids weight")
        var we = kw_int("input", pred)
        we.put_int("target", targ)
        we.put_int("weight", s_fill(s, ints2(3, 1), Float32(0.5)))
        require(len(s_numpy(s, s_op(s, "mse_loss", we))) == 1, "a per-row weighted mse is not one value")
    finally:
        pb_free(s)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_conv()
        elif which == 1:
            check_pool()
        elif which == 2:
            check_resize_pad()
        elif which == 3:
            check_extra()
        elif which == 4:
            check_rest()
        else:
            check_flip_scatter()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["conv", "pool", "resize_pad", "extra", "rest", "flip_scatter"]
    for k in range(len(names)):  # small-loop(6 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c session"))
