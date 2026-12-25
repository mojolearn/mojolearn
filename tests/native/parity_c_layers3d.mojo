# SPDX-License-Identifier: Apache-2.0
"""SEQUENTIAL'S 3-D LAYERS, LAYER OBJECTS, AFNO2D AND THE 3-D U-NET AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09),
from old tests with no successor check (parity-audit-E, verdict MISSING): test_nn_conv3d_boundary,
test_sequential_3d_infer (the layer and sliding-window rows; Session.flip is in parity_c_session),
test_sequential_layers3d and test_sequential_afno2d (216b2387dc:bindings/mojolearn/tests/<file>.py; each check names its
old test and takes its expected values and `match=` words). Driven by name through
checks/native_tests/parity_c_common.mojo; the layer objects are the specifications of core/schema/nn_layers.json
(Conv3d, ConvTranspose2d, ConvTranspose3d, Upsample, AFNO2D) handed to Sequential.add as its `kind`.

  check_conv3d_describe       conv3d / max_pool3d / avg_pool3d / adaptive_avg_pool3d packed words; padding='valid' 0
  check_conv3d_refusals       the twelve add-time refusals and the three fit-time ones
  check_conv3d_fit            the old `_model()`: predict (12, 1) finite, state_dict shapes (3, 1, 3, 3, 3), (3,),
                              (4, 3, 1, 2, 2), no 3.bias; load_state_dict into a fresh model and a checkpoint predict
                              the same bits; adaptive_avg_pool3d 5 -> 2 fits finite; conv3d(8, 3) initial weights
                              within PyTorch's 1 / sqrt(fan_in) and the largest above half of it
  check_3d_norms_flip         batch_norm3d / instance_norm3d / flip descriptions; nine add refusals; four fit
                              refusals; a 3-D norm model fits finite, keeps running statistics and round-trips
  check_layer_objects         Conv3d / ConvTranspose2d / ConvTranspose3d / AFNO2D objects append the method's layer;
                              Upsample chooses the 3-D / 2-D record by the input's rank; upsample's three ways to
                              state three axes == Upsample on a volume (lane w685: upsample3d folded in, refused by
                              name); in_channels checked; nine construction refusals; upsample / conv_transpose3d
                              method refusals; conv_transpose3d's state_dict layout (4, 3, 1, 2, 3)
  check_layers3d_fit          the layer-object 3-D model fits finite, predict (4,)
  check_unet3d                UNet((2, 4, 4)) layer names; trilinear / instance options; dice_ce fit, logits (2, 64);
                              a 2-D UNet has conv2d; three refusals
  check_afno2d                afno2d(8) == the explicit defaults; five construction refusals; two input refusals;
                              FourCastNet's parameter shapes
  check_sliding_window        the refusals of sliding_window_inference that the core form carries; another model and
                              another input refused

Light: fixtures of at most 12 volumes of 4 x 4 x 4 and one or two epochs; serial.
"""
from checks.libm_ref import sqrt  # the reference math: libm (tools/identity_math_lint.py)
from std.memory import bitcast
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_new, pb_free, has_words, shown, same_texts
from native.parity_c_common import (
    Block, seq_new, add_ok, add0, add_refusal, compile_ok, layers_of, Layers, names_are, same_layers,
    same_model_layers, spec_new, add_spec_refusal, state_dict, state_names, state_shape, load_state, params_of,
    predict, fit_y, fit_y_refusal, pc_fit_refusal, pc_call_refusal, kw_int, kw_float, kw_text, kw_bool, kw_ints,
    put_ints, put_floats, ints1, ints2, ints3, ints4, refused_with, accepted, all_finite, same64, same_ints,
    shown_ints, scratch_path, drop_file, save_model, load_model, grid, field_values, call0_refusal,
)


def _pack(d: Int, h: Int, w: Int) -> Int:
    return d | (h << 10) | (w << 20)


def _ints5(a: Int, b: Int, c: Int, d: Int, e: Int) -> List[Int]:
    var out: List[Int] = [a, b, c, d, e]
    return out^


def _six(a: Int, b: Int, c: Int, d: Int, e: Int, f: Int) -> List[Int]:
    var out: List[Int] = [a, b, c, d, e, f]
    return out^


def _vol(n: Int, d: Int) -> List[Float32]:
    return grid(n * d, 7, 13, 8)


def _ys(n: Int) -> List[Float32]:
    return grid(n, 5, 11, 16)


def _prod(shape: List[Int]) -> Int:
    var p = 1
    for k in range(len(shape)):  # small-loop(a sample's rank)
        p *= shape[k]
    return p


def _fit_once(m: Int, x: List[Float32], n: Int, d: Int) raises -> List[Float64]:
    """The old `fit_once`: compile(mse, sgd, 0.01), fit one epoch on y = linspace(-1, 1, n) in one batch, predict."""
    compile_ok(m, "mse", "sgd", 0.01)
    var y = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture)
        y[i] = Float32(-1.0 + 2.0 * Float64(i) / Float64(max(n - 1, 1)))
    var kw = kw_int("epochs", 1)
    kw.put_int("batch_size", n)
    kw.put_bool("shuffle", False)
    kw.put_int("seed", 0)
    var block = Block()
    var said = pc_fit_refusal(m, x, n, d, 1, y, 1, List[Int32](), kw, block)
    if said.byte_length() > 0:
        raise Error(said)
    return predict(m, x, n, d, 1)


def check_conv3d_describe() raises:
    """test_nn_conv3d_boundary test_layers_describe_their_arguments and test_valid_padding_is_zero."""
    var m = seq_new(ints4(2, 6, 6, 6))
    try:
        var c = kw_int("out_channels", 4)
        put_ints(c, "kernel_size", ints3(3, 1, 3))
        put_ints(c, "stride", ints3(1, 2, 1))
        put_ints(c, "padding", ints3(1, 0, 1))
        put_ints(c, "dilation", ints3(2, 1, 1))
        c.put_int("groups", 2)
        c.put_bool("bias", False)
        add_ok(m, "conv3d", c)
        var mp = kw_int("kernel_size", 2)
        mp.put_int("padding", 1)
        mp.put_bool("ceil_mode", True)
        add_ok(m, "max_pool3d", mp)
        var ap = kw_int("kernel_size", 3)
        ap.put_int("stride", 1)
        ap.put_int("padding", 1)
        ap.put_bool("count_include_pad", False)
        ap.put_int("divisor_override", 7)
        add_ok(m, "avg_pool3d", ap)
        add_ok(m, "adaptive_avg_pool3d", kw_ints("output_size", ints3(1, 2, 1)))
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        var l = layers_of(m)
        var want: List[String] = ["conv3d", "max_pool3d", "avg_pool3d", "adaptive_avg_pool3d", "flatten", "linear"]
        names_are(l, want, "3-D layers")
        require(same_ints(l.args[0], _six(4, _pack(3, 1, 3), _pack(1, 2, 1), _pack(1, 0, 1), 0 + 2 * 2,
                                          _pack(2, 1, 1))), "conv3d words " + shown_ints(l.args[0]))
        require(same_ints(l.args[1], _six(_pack(2, 2, 2), _pack(2, 2, 2), _pack(1, 1, 1), _pack(1, 1, 1), 1, 0)),
                "max_pool3d words " + shown_ints(l.args[1]))
        require(same_ints(l.args[2], _six(_pack(3, 3, 3), _pack(1, 1, 1), _pack(1, 1, 1), 0, 0, 7)),
                "avg_pool3d words " + shown_ints(l.args[2]))
        require(same_ints(l.args[3], _six(_pack(1, 2, 1), 0, 0, 0, 0, 0)), "adaptive_avg_pool3d words")
    finally:
        pb_free(m)
    var v = seq_new(ints4(1, 4, 4, 4))
    try:
        var c = kw_int("out_channels", 2)
        c.put_int("kernel_size", 3)
        c.put_text("padding", "valid")
        add_ok(v, "conv3d", c)
        require(layers_of(v).args[0][3] == 0, "conv3d padding='valid' is not 0")
    finally:
        pb_free(v)


def _conv3d_refusal(scenario: Int) raises -> String:
    var m = seq_new(ints4(1, 4, 4, 4))
    try:
        var k = Kw()
        if scenario == 0:
            k = kw_int("out_channels", 2)
            put_ints(k, "kernel_size", ints2(3, 3))
            return add_refusal(m, "conv3d", k)
        if scenario == 1:
            k = kw_int("out_channels", 2)
            k.put_int("kernel_size", 3)
            k.put_text("padding", "full")
            return add_refusal(m, "conv3d", k)
        if scenario == 2:
            k = kw_int("out_channels", 2)
            k.put_int("kernel_size", 3)
            k.put_int("stride", 2)
            k.put_text("padding", "same")
            return add_refusal(m, "conv3d", k)
        if scenario == 3:
            k = kw_int("out_channels", 2)
            k.put_int("kernel_size", 2)
            k.put_text("padding", "same")
            return add_refusal(m, "conv3d", k)
        if scenario == 4:
            k = kw_int("out_channels", 0)
            k.put_int("kernel_size", 3)
            return add_refusal(m, "conv3d", k)
        if scenario == 5:
            k = kw_int("out_channels", 2)
            k.put_int("kernel_size", 3)
            k.put_int("stride", 0)
            return add_refusal(m, "conv3d", k)
        if scenario == 6:
            k = kw_int("out_channels", 2)
            k.put_int("kernel_size", 2048)
            return add_refusal(m, "conv3d", k)
        if scenario == 7:
            k = kw_int("kernel_size", 2)
            k.put_bool("return_indices", True)
            return add_refusal(m, "max_pool3d", k)
        if scenario == 8:
            k = kw_int("kernel_size", 2)
            k.put_int("padding", 2)
            return add_refusal(m, "max_pool3d", k)
        if scenario == 9:
            k = kw_ints("kernel_size", ints3(3, 3, 2))
            put_ints(k, "padding", ints3(1, 1, 2))
            return add_refusal(m, "avg_pool3d", k)
        if scenario == 10:
            k = kw_int("kernel_size", 2)
            k.put_int("divisor_override", 0)
            return add_refusal(m, "avg_pool3d", k)
        return add_refusal(m, "adaptive_avg_pool3d", kw_int("output_size", 0))
    finally:
        pb_free(m)


def _built_refusal(shape: List[Int], scenario: Int) raises -> String:
    var m = seq_new(shape)
    try:
        var k = kw_int("out_channels", 2 if scenario == 0 else 3)
        k.put_int("kernel_size", 3 if scenario == 0 else (1 if scenario == 1 else 5))
        if scenario == 1:
            k.put_int("groups", 2)
        add_ok(m, "conv3d", k)
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        compile_ok(m, "mse", "adam", 0.001)
        var d = _prod(shape)
        return fit_y_refusal(m, List[Float32](length=4 * d, fill=Float32(0)), 4, d, 1,
                             List[Float32](length=4, fill=Float32(0)), 1)
    finally:
        pb_free(m)


def check_conv3d_refusals() raises:
    """test_nn_conv3d_boundary test_refusals_at_add (12) and test_refusals_at_fit (3)."""
    var words: List[String] = [
        "tuple of three", "'valid' or 'same'", "strided", "even on every axis", "out_channels", "stride", "1023",
        "return_indices", "half of kernel_size", "half of kernel_size", "divisor_override", "output_size",
    ]
    for c in range(len(words)):  # small-loop(12 cases)
        refused_with(_conv3d_refusal(c), words[c], "conv3d add case " + String(c))
    refused_with(_built_refusal(ints3(2, 4, 4), 0), "depth", "conv3d on a (C, H, W) sample")
    refused_with(_built_refusal(ints4(2, 4, 4, 4), 1), "groups", "conv3d(3, 1, groups=2)")
    refused_with(_built_refusal(ints4(2, 4, 4, 4), 2), "larger", "conv3d(3, 5) on 4 x 4 x 4")


def _conv3d_model() raises -> Int:
    """test_nn_conv3d_boundary `_model()`."""
    var m = seq_new(ints4(1, 4, 4, 4))
    var a = kw_int("out_channels", 3)
    a.put_int("kernel_size", 3)
    a.put_int("padding", 1)
    add_ok(m, "conv3d", a)
    add0(m, "relu")
    add_ok(m, "max_pool3d", kw_int("kernel_size", 2))
    var b = kw_int("out_channels", 4)
    put_ints(b, "kernel_size", ints3(1, 2, 2))
    b.put_int("groups", 1)
    b.put_bool("bias", False)
    add_ok(m, "conv3d", b)
    add_ok(m, "avg_pool3d", kw_ints("kernel_size", ints3(2, 1, 1)))
    add_ok(m, "adaptive_avg_pool3d", kw_int("output_size", 1))
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("out_features",1))
    compile_ok(m, "mse", "sgd", 0.01)
    return m


def check_conv3d_fit() raises:
    """test_nn_conv3d_boundary test_fit_predict_state_dict_and_checkpoint_round_trip,
    test_adaptive_pool_takes_uneven_windows and test_initial_weights_follow_pytorch_bounds."""
    var x = _vol(12, 64)
    var y = _ys(12)
    var m = _conv3d_model()
    var fresh = _conv3d_model()
    var path = scratch_path("conv3d.ckpt")
    try:
        var kw = kw_int("epochs", 2)
        kw.put_int("batch_size", 4)
        kw.put_bool("shuffle", False)
        kw.put_int("seed", 0)
        var block = Block()
        accepted(pc_fit_refusal(m, x, 12, 64, 1, y, 1, List[Int32](), kw, block), "the 3-D model's fit")
        var pred = predict(m, x, 12, 64, 1)
        require(len(pred) == 12 and all_finite(pred) and all_finite(params_of(m)), "predict / params_ not finite")
        require(same_ints(state_shape(m, "0.weight"), _ints5(3, 1, 3, 3, 3)), "0.weight")
        require(same_ints(state_shape(m, "0.bias"), ints1(3)), "0.bias")
        require(same_ints(state_shape(m, "3.weight"), _ints5(4, 3, 1, 2, 2)), "3.weight")
        var names = state_names(m)
        for i in range(len(names)):  # small-loop(a model's tensors)
            require(names[i] != "3.bias", "bias=False holds a 3.bias")
        fit_y(fresh, x, 12, 64, 1, y, 1, 1, 12, 1)
        load_state(fresh, state_dict(m))
        require(same64(predict(fresh, x, 12, 64, 1), pred), "load_state_dict predicts other bits")
        save_model(m, path)
        var back = load_model(path)
        try:
            names_are(layers_of(back), layers_of(m).names, "the checkpoint's layers")
            require(same64(predict(back, x, 12, 64, 1), pred), "the checkpoint predicts other bits")
            require(same64(params_of(back), params_of(m)), "the checkpoint's params_ differ")
        finally:
            pb_free(back)
    finally:
        pb_free(m)
        pb_free(fresh)
        drop_file(path)
    var u = seq_new(ints4(1, 5, 4, 4))
    try:
        add_ok(u, "adaptive_avg_pool3d", kw_ints("output_size", ints3(2, 2, 2)))
        add0(u, "flatten")
        add_ok(u, "linear", kw_int("out_features",1))
        compile_ok(u, "mse", "adam", 0.001)
        var xu = List[Float32](length=4 * 80, fill=Float32(0))
        fit_y(u, xu, 4, 80, 1, List[Float32](length=4, fill=Float32(0)), 1, 1, 0, 0)
        require(all_finite(predict(u, xu, 4, 80, 1)), "adaptive_avg_pool3d 5 -> 2 predicts non-finite")
    finally:
        pb_free(u)
    var b = seq_new(ints4(1, 4, 4, 4))
    try:
        var c = kw_int("out_channels", 8)
        c.put_int("kernel_size", 3)
        c.put_int("padding", 1)
        add_ok(b, "conv3d", c)
        add0(b, "flatten")
        add_ok(b, "linear", kw_int("out_features",1))
        compile_ok(b, "mse", "sgd", 1e-9)
        fit_y(b, x, 12, 64, 1, y, 1, 1, 12, 3)
        var fields = state_dict(b)
        var w = field_values(fields, "0.weight")
        var bias = field_values(fields, "0.bias")
        var bound = 1.0 / sqrt(27.0)
        var largest = 0.0
        for i in range(len(w)):  # small-loop(216 weights)
            largest = max(largest, abs(w[i]))
        var largest_b = 0.0
        for i in range(len(bias)):  # small-loop(8 biases)
            largest_b = max(largest_b, abs(bias[i]))
        require(largest <= bound * (1.0 + 1e-6) and largest_b <= bound * (1.0 + 1e-6),
                "conv3d initial weights past 1 / sqrt(fan_in): " + String(largest) + " / " + String(largest_b))
        require(largest > 0.5 * bound, "conv3d initial weights all below half the bound: " + String(largest))
    finally:
        pb_free(b)


def check_3d_norms_flip() raises:
    """test_sequential_3d_infer test_3d_layers_describe_their_arguments, test_3d_layer_refusals_at_add,
    test_3d_layer_refusals_at_fit and test_3d_norm_model_fits_finite_and_saves_its_statistics."""
    var m = seq_new(ints4(2, 3, 4, 4))
    try:
        var bn = kw_int("num_features", 2)
        bn.put_float("momentum", 0.25)
        add_ok(m, "batch_norm3d", bn)
        var inn = kw_int("num_features", 2)
        inn.put_bool("affine", True)
        inn.put_bool("track_running_stats", True)
        add_ok(m, "instance_norm3d", inn)
        add_ok(m, "flip", kw_ints("dims", ints2(1, -1)))
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        var l = layers_of(m)
        var want: List[String] = ["batch_norm", "instance_norm", "flip", "flatten", "linear"]
        names_are(l, want, "3-D norms and flip")
        require(l.args[0][0] == 2 and l.args[0][2] == 3
                and l.args[0][1] == Int(bitcast[DType.int32](Float32(0.25))), "batch_norm3d(2, momentum=0.25)")
        require(l.args[1][2] == 3 and l.args[1][3] == 1 and l.args[1][4] == 1, "instance_norm3d words")
        require(l.args[2][0] == (1 << 0) | (1 << 8), "flip((1, -1)) mask " + String(l.args[2][0]))
    finally:
        pb_free(m)
    var r = seq_new(ints4(2, 3, 4, 4))
    try:
        refused_with(add_refusal(r, "flip", kw_int("dims", 0)), "batch axis", "flip(0)")
        refused_with(add_refusal(r, "flip", kw_ints("dims", ints2(1, 1))), "twice", "flip((1, 1))")
        refused_with(add_refusal(r, "flip", kw_int("dims", 9)), "[-8, 8]", "flip(9)")
        refused_with(add_refusal(r, "flip", kw_ints("dims", List[Int]())), "at least one", "flip(())")
        var b1 = kw_int("num_features", 2)
        b1.put_float("momentum", 2.0)
        refused_with(add_refusal(r, "batch_norm3d", b1), "momentum", "batch_norm3d momentum 2")
        var b2 = kw_int("num_features", 2)
        b2.put_none("momentum")
        refused_with(add_refusal(r, "batch_norm3d", b2), "momentum=None", "batch_norm3d momentum None")
        var b3 = kw_int("num_features", 2)
        b3.put_bool("affine", False)
        refused_with(add_refusal(r, "batch_norm3d", b3), "affine=False", "batch_norm3d affine=False")
        var b4 = kw_int("num_features", 2)
        b4.put_bool("track_running_stats", False)
        refused_with(add_refusal(r, "batch_norm3d", b4), "track_running_stats=False", "batch_norm3d untracked")
        var i1 = kw_int("num_features", 2)
        i1.put_none("momentum")
        refused_with(add_refusal(r, "instance_norm3d", i1), "momentum=None", "instance_norm3d momentum None")
    finally:
        pb_free(r)
    var words: List[String] = ["(channels, depth, height, width)", "(channels, depth, height, width)", "sample axes",
                               "twice"]
    for c in range(4):  # small-loop(4 cases)
        var b = seq_new(ints3(2, 4, 4))
        try:
            if c == 0:
                add_ok(b, "batch_norm3d", kw_int("num_features", 2))
            elif c == 1:
                add_ok(b, "instance_norm3d", kw_int("num_features", 2))
            elif c == 2:
                add_ok(b, "flip", kw_int("dims", 4))
            else:
                add_ok(b, "flip", kw_ints("dims", ints2(-1, 3)))
            add0(b, "flatten")
            add_ok(b, "linear", kw_int("out_features",1))
            compile_ok(b, "mse", "adam", 0.001)
            refused_with(fit_y_refusal(b, List[Float32](length=128, fill=Float32(0)), 4, 32, 1,
                                       List[Float32](length=4, fill=Float32(0)), 1), words[c], "3-D fit case " + String(c))
        finally:
            pb_free(b)
    var x = _vol(8, 64)
    var y = _ys(8)
    var n = seq_new(ints4(1, 4, 4, 4))
    var path = scratch_path("norm3d.ckpt")
    try:
        var c = kw_int("out_channels", 2)
        c.put_int("kernel_size", 3)
        c.put_int("padding", 1)
        add_ok(n, "conv3d", c)
        add_ok(n, "batch_norm3d", kw_int("num_features", 2))
        add0(n, "relu")
        var inn = kw_int("num_features", 2)
        inn.put_bool("affine", True)
        inn.put_bool("track_running_stats", True)
        add_ok(n, "instance_norm3d", inn)
        add_ok(n, "adaptive_avg_pool3d", kw_int("output_size", 1))
        add0(n, "flatten")
        add_ok(n, "linear", kw_int("out_features",1))
        compile_ok(n, "mse", "adam", 0.01)
        var kw = kw_int("epochs", 2)
        kw.put_int("batch_size", 4)
        kw.put_bool("shuffle", False)
        var block = Block()
        accepted(pc_fit_refusal(n, x, 8, 64, 1, y, 1, List[Int32](), kw, block), "the 3-D norm model's fit")
        var out = predict(n, x, 8, 64, 1)
        require(len(out) == 8 and all_finite(out), "the 3-D norm model predicts non-finite")
        var names = state_names(n)
        var need: List[String] = ["1.running_mean", "1.running_var", "3.running_mean", "3.running_var", "3.weight",
                                  "3.bias"]
        for k in range(len(need)):  # small-loop(6 names)
            var found = False
            for i in range(len(names)):  # small-loop(a model's tensors)
                if names[i] == need[k]:
                    found = True
            require(found, "state_dict has no " + need[k])
        save_model(n, path)
        var back = load_model(path)
        try:
            require(same64(predict(back, x, 8, 64, 1), out), "the checkpoint predicts other bits")
        finally:
            pb_free(back)
    finally:
        pb_free(n)
        drop_file(path)


def _conv3d_spec(in_c: Int, out_c: Int, kernel: Int, padding: Int) raises -> Int:
    var k = kw_int("in_channels", in_c)
    k.put_int("out_channels", out_c)
    k.put_int("kernel_size", kernel)
    k.put_int("padding", padding)
    return spec_new(String("Conv3d"), k)


def _spec_refusal(name: String, kw: Kw) raises -> String:
    var h = 0
    try:
        h = spec_new(name, kw)
    except error:
        return String(error)
    pb_free(h)
    return String("")


def _upsample_volume_form(c: Int) -> Kw:
    """lane w685: upsample's three ways to upsample a (1, 2, 2, 2) volume by 2 with 'nearest': 0 the number (the
    input's rank when added), 1 the scale_factor triple, 2 the number with dims=3."""
    if c == 1:
        return kw_ints("scale_factor", ints3(2, 2, 2))
    var kw = kw_int("scale_factor", 2)
    if c == 2:
        kw.put_int("dims", 3)
    return kw^


def check_layer_objects() raises:
    """test_sequential_layers3d test_layer_object_appends_the_method_layer, test_upsample_object_chooses_by_rank,
    test_upsample_trilinear_method_is_upsample3d, test_in_channels_is_checked, test_construction_refusals,
    test_method_refusals and test_conv_transpose3d_state_dict_layout; test_sequential_afno2d
    test_layer_object_appends_the_method_layer."""
    # Conv3d(2, 3, 3, padding=1) == conv3d(3, 3, padding=1)
    var a = seq_new(ints4(2, 4, 4, 4))
    var b = seq_new(ints4(2, 4, 4, 4))
    var s = _conv3d_spec(2, 3, 3, 1)
    try:
        accepted(add_spec_refusal(a, s), "append(Conv3d)")
        var c = kw_int("out_channels", 3)
        c.put_int("kernel_size", 3)
        c.put_int("padding", 1)
        add_ok(b, "conv3d", c)
        require(same_model_layers(a, b), "append(Conv3d(...)) is not conv3d(...)")
    finally:
        pb_free(a)
        pb_free(b)
        pb_free(s)
    # ConvTranspose2d(2, 4, 2, stride=2) == conv_transpose2d(4, 2, stride=2)
    var a2 = seq_new(ints3(2, 3, 3))
    var b2 = seq_new(ints3(2, 3, 3))
    var k2 = kw_int("in_channels", 2)
    k2.put_int("out_channels", 4)
    k2.put_int("kernel_size", 2)
    k2.put_int("stride", 2)
    var s2 = spec_new(String("ConvTranspose2d"), k2)
    try:
        accepted(add_spec_refusal(a2, s2), "append(ConvTranspose2d)")
        var c = kw_int("out_channels", 4)
        c.put_int("kernel_size", 2)
        c.put_int("stride", 2)
        add_ok(b2, "conv_transpose2d", c)
        require(same_model_layers(a2, b2), "append(ConvTranspose2d(...)) is not conv_transpose2d(...)")
    finally:
        pb_free(a2)
        pb_free(b2)
        pb_free(s2)
    # ConvTranspose3d(2, 4, (1, 2, 2), stride=2) == conv_transpose3d(4, (1, 2, 2), stride=2)
    var a3 = seq_new(ints4(2, 2, 2, 2))
    var b3 = seq_new(ints4(2, 2, 2, 2))
    var k3 = kw_int("in_channels", 2)
    k3.put_int("out_channels", 4)
    put_ints(k3, "kernel_size", ints3(1, 2, 2))
    k3.put_int("stride", 2)
    var s3 = spec_new(String("ConvTranspose3d"), k3)
    try:
        accepted(add_spec_refusal(a3, s3), "append(ConvTranspose3d)")
        var c = kw_int("out_channels", 4)
        put_ints(c, "kernel_size", ints3(1, 2, 2))
        c.put_int("stride", 2)
        add_ok(b3, "conv_transpose3d", c)
        require(same_model_layers(a3, b3), "append(ConvTranspose3d(...)) is not conv_transpose3d(...)")
    finally:
        pb_free(a3)
        pb_free(b3)
        pb_free(s3)
    # AFNO2D(4, ...) == afno2d(4, ...)
    var fa = seq_new(ints3(4, 6, 4))
    var fb = seq_new(ints3(4, 6, 4))
    var fk = kw_int("hidden_size", 4)
    fk.put_int("num_blocks", 2)
    fk.put_float("sparsity_threshold", 0.02)
    fk.put_float("hard_thresholding_fraction", 0.5)
    fk.put_int("hidden_size_factor", 2)
    var fs = spec_new(String("AFNO2D"), fk)
    try:
        accepted(add_spec_refusal(fa, fs), "append(AFNO2D)")
        add_ok(fb, "afno2d", fk)
        require(same_model_layers(fa, fb), "append(AFNO2D(...)) is not afno2d(...)")
    finally:
        pb_free(fa)
        pb_free(fb)
        pb_free(fs)
    # Upsample chooses by rank
    var ranks: List[Int] = [4, 3, 4]
    var want: List[String] = ["upsample3d", "upsample", "upsample3d"]
    for c in range(3):  # small-loop(3 cases)
        var m = seq_new(ints4(1, 2, 2, 2) if ranks[c] == 4 else ints3(1, 2, 2))
        var uk = Kw()
        if c == 0:
            uk.put_int("scale_factor", 2)
        elif c == 1:
            uk.put_int("scale_factor", 2)
            uk.put_text("mode", "bilinear")
        else:
            put_ints(uk, "size", ints3(3, 4, 5))
            uk.put_text("mode", "trilinear")
        var us = spec_new(String("Upsample"), uk)
        try:
            accepted(add_spec_refusal(m, us), "append(Upsample) case " + String(c))
            var l = layers_of(m)
            require(l.count() == 1, "Upsample case " + String(c) + " appended " + String(l.count()) + " layers")
            require(l.names[0] == want[c], "Upsample case " + String(c) + " appended " + l.names[0])
        finally:
            pb_free(m)
            pb_free(us)
    # lane w685 (upsample3d folded into upsample): one upsample, its rank from the call or the input. On (1, 2, 2, 2)
    # samples upsample(scale_factor=2) (stating no rank: the input's four axes), upsample(scale_factor=(2, 2, 2)) and
    # upsample(scale_factor=2, dims=3) each append the one 3-D nearest record (named upsample3d, its kind), the same as
    # the Upsample object; upsample(scale_factor=2, mode='trilinear') the 3-D trilinear one
    var ref3 = seq_new(ints4(1, 2, 2, 2))
    var spec3 = spec_new(String("Upsample"), kw_int("scale_factor", 2))
    try:
        accepted(add_spec_refusal(ref3, spec3), "append(Upsample(scale_factor=2)) on a volume")
        for c in range(3):  # small-loop(3 call forms)
            var m = seq_new(ints4(1, 2, 2, 2))
            try:
                add_ok(m, "upsample", _upsample_volume_form(c))
                var l = layers_of(m)
                require(l.count() == 1 and l.names[0] == "upsample3d",
                        "upsample form " + String(c) + " appended " + l.names[0])
                require(same_model_layers(m, ref3), "upsample form " + String(c) + " is not Upsample(scale_factor=2)")
            finally:
                pb_free(m)
    finally:
        pb_free(ref3)
        pb_free(spec3)
    var ua = seq_new(ints4(1, 2, 2, 2))
    try:
        var uk = kw_int("scale_factor", 2)
        uk.put_text("mode", "trilinear")
        add_ok(ua, "upsample", uk)
        var l = layers_of(ua)
        require(l.count() == 1 and l.names[0] == "upsample3d", "upsample(trilinear) appended " + l.names[0])
    finally:
        pb_free(ua)
    # a model whose input is not known when the layer is added: a number and 'nearest' keep the 1-D / 2-D record
    var lazy = seq_new(List[Int]())
    try:
        add_ok(lazy, "upsample", kw_int("scale_factor", 2))
        var l = layers_of(lazy)
        require(l.count() == 1 and l.names[0] == "upsample", "a lazy upsample(scale_factor=2) appended " + l.names[0])
    finally:
        pb_free(lazy)
    # in_channels is checked
    var ic = seq_new(ints4(2, 4, 4, 4))
    var sic = _conv3d_spec(3, 4, 3, 0)
    try:
        refused_with(add_spec_refusal(ic, sic), "in_channels=3 but its input has 2 channels", "Conv3d(3, ...) on 2")
    finally:
        pb_free(ic)
        pb_free(sic)
    var nos = seq_new(List[Int]())
    var kt = kw_int("in_channels", 2)
    kt.put_int("out_channels", 4)
    kt.put_int("kernel_size", 2)
    var st = spec_new(String("ConvTranspose3d"), kt)
    try:
        # (lane w640, S4: accepted, as torch's Sequential takes it; in_channels is checked when the model is built)
        accepted(add_spec_refusal(nos, st), "ConvTranspose3d without input_shape")
        require(layers_of(nos).count() == 1, "ConvTranspose3d without input_shape appended no layer")
    finally:
        pb_free(nos)
        pb_free(st)
    var after = seq_new(ints4(1, 4, 4, 4))
    var k5 = kw_int("in_channels", 5)
    k5.put_int("out_channels", 2)
    k5.put_int("kernel_size", 2)
    k5.put_int("stride", 2)
    var s5 = spec_new(String("ConvTranspose3d"), k5)
    var s4 = _conv3d_spec(4, 1, 1, 0)
    try:
        var c = kw_int("out_channels", 5)
        c.put_int("kernel_size", 3)
        c.put_int("padding", 1)
        add_ok(after, "conv3d", c)
        add0(after, "relu")
        accepted(add_spec_refusal(after, s5), "ConvTranspose3d(5, ...) after conv3d(5)")
        refused_with(add_spec_refusal(after, s4), "in_channels=4 but its input has 2 channels", "Conv3d(4, ...) on 2")
    finally:
        pb_free(after)
        pb_free(s5)
        pb_free(s4)
    # construction refusals
    var r0 = kw_int("in_channels", 1)
    r0.put_int("out_channels", 2)
    r0.put_int("kernel_size", 3)
    r0.put_text("padding_mode", "reflect")
    refused_with(_spec_refusal(String("Conv3d"), r0), "padding_mode must be 'zeros'", "Conv3d padding_mode")
    var r1 = kw_int("in_channels", 1)
    r1.put_int("out_channels", 2)
    r1.put_int("kernel_size", 2)
    r1.put_int("stride", 2)
    r1.put_int("output_padding", 2)
    refused_with(_spec_refusal(String("ConvTranspose3d"), r1), "output_padding must be smaller", "CT3 output_padding")
    var r2 = kw_int("in_channels", 1)
    r2.put_int("out_channels", 3)
    r2.put_int("kernel_size", 2)
    r2.put_int("groups", 2)
    refused_with(_spec_refusal(String("ConvTranspose3d"), r2), "groups must divide out_channels", "CT3 groups")
    var r3 = kw_int("in_channels", 1)
    r3.put_int("out_channels", 2)
    r3.put_int("kernel_size", 2)
    r3.put_int("dilation", 200)
    refused_with(_spec_refusal(String("ConvTranspose3d"), r3), "dilation must be at most 127", "CT3 dilation 200")
    var r4 = kw_int("in_channels", 1)
    r4.put_int("out_channels", 2)
    put_ints(r4, "kernel_size", ints2(2, 3))
    refused_with(_spec_refusal(String("ConvTranspose2d"), r4), "kernel_size", "ConvTranspose2d kernel (2, 3)")
    var r5 = Kw()
    refused_with(_spec_refusal(String("Upsample"), r5), "either size or scale_factor", "Upsample()")
    var r6 = kw_int("scale_factor", 2)
    r6.put_text("mode", "bicubic")
    refused_with(_spec_refusal(String("Upsample"), r6), "mode must be", "Upsample(mode='bicubic')")
    var r7 = kw_int("scale_factor", 2)
    r7.put_bool("recompute_scale_factor", True)
    refused_with(_spec_refusal(String("Upsample"), r7), "recompute_scale_factor", "Upsample(recompute_scale_factor)")
    var r8 = kw_ints("scale_factor", ints3(2, 2, 3))
    r8.put_text("mode", "trilinear")
    refused_with(_spec_refusal(String("Upsample"), r8), "scale_factor must be one positive", "Upsample((2, 2, 3))")
    # method refusals
    var mr = seq_new(List[Int]())
    try:
        # (lane w685: upsample3d is removed, refused naming upsample; the 3-D form's refusals are upsample's)
        refused_with(add_refusal(mr, "upsample3d", kw_int("scale_factor", 2)),
                     "'upsample3d': it was removed; use upsample(", "upsample3d (removed)")
        var u1 = kw_int("scale_factor", 2)
        u1.put_text("mode", "bilinear")
        u1.put_int("dims", 3)
        refused_with(add_refusal(mr, "upsample", u1), "state different numbers of spatial axes",
                     "upsample bilinear dims=3")
        var u2 = kw_int("scale_factor", 2)
        u2.put_bool("align_corners", True)
        u2.put_int("dims", 3)
        refused_with(add_refusal(mr, "upsample", u2), "align_corners", "upsample dims=3 align_corners")
        refused_with(add_refusal(mr, "upsample", kw_ints("scale_factor", ints3(2, 2, 3))),
                     "scale_factor must be one positive", "upsample((2, 2, 3))")
        var u4 = kw_int("scale_factor", 2)
        u4.put_int("dims", 4)
        refused_with(add_refusal(mr, "upsample", u4), "dims must be 1, 2 or 3", "upsample dims=4")
    finally:
        pb_free(mr)
    var ct = seq_new(ints3(2, 4, 4))
    try:
        var c = kw_int("out_channels", 2)
        c.put_int("kernel_size", 2)
        add_ok(ct, "conv_transpose3d", c)
        add0(ct, "flatten")
        add_ok(ct, "linear", kw_int("out_features",1))
        var said = String("")
        try:
            _ = _fit_once(ct, _vol(2, 32), 2, 32)
        except error:
            said = String(error)
        refused_with(said, "ConvTranspose3d", "conv_transpose3d on a (C, H, W) sample")
    finally:
        pb_free(ct)
    # conv_transpose3d's state_dict layout
    var lay = seq_new(ints4(4, 2, 2, 2))
    try:
        var c = kw_int("out_channels", 6)
        put_ints(c, "kernel_size", ints3(1, 2, 3))
        c.put_int("groups", 2)
        add_ok(lay, "conv_transpose3d", c)
        add0(lay, "flatten")
        add_ok(lay, "linear", kw_int("out_features",1))
        _ = _fit_once(lay, _vol(2, 32), 2, 32)
        require(same_ints(state_shape(lay, "0.weight"), _ints5(4, 3, 1, 2, 3)), "conv_transpose3d 0.weight")
        require(same_ints(state_shape(lay, "0.bias"), ints1(6)), "conv_transpose3d 0.bias")
    finally:
        pb_free(lay)


def check_layers3d_fit() raises:
    """test_sequential_layers3d test_shapes_and_finite_fit."""
    var m = seq_new(ints4(2, 2, 3, 2))
    var k = kw_int("in_channels", 2)
    k.put_int("out_channels", 4)
    k.put_int("kernel_size", 2)
    k.put_int("stride", 2)
    put_ints(k, "output_padding", ints3(1, 0, 1))
    k.put_int("groups", 2)
    var ct = spec_new(String("ConvTranspose3d"), k)
    var uk = kw_ints("size", ints3(6, 7, 6))
    uk.put_text("mode", "trilinear")
    uk.put_bool("align_corners", True)
    var up = spec_new(String("Upsample"), uk)
    var cv = _conv3d_spec(4, 1, 1, 0)
    try:
        accepted(add_spec_refusal(m, ct), "append(ConvTranspose3d)")
        add0(m, "relu")
        accepted(add_spec_refusal(m, up), "append(Upsample trilinear)")
        add_ok(m, "batch_norm3d", kw_int("num_features", 4))
        var inn = kw_int("num_features", 4)
        inn.put_bool("affine", True)
        add_ok(m, "instance_norm3d", inn)
        accepted(add_spec_refusal(m, cv), "append(Conv3d(4, 1, 1))")
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        var out = _fit_once(m, _vol(4, 24), 4, 24)
        require(len(out) == 4 and all_finite(out) and all_finite(params_of(m)), "the 3-D layer model is not finite")
    finally:
        pb_free(m)
        pb_free(ct)
        pb_free(up)
        pb_free(cv)


def _unet(size: List[Int], upsampling: String, norm: String) raises -> Int:
    var kw = Kw()
    kw.put_int("in_channels", 1)
    kw.put_int("out_channels", 2)
    if len(size) == 1:
        kw.put_int("size", size[0])
    else:
        put_ints(kw, "size", size)
    kw.put_int("depth", 1)
    kw.put_int("base_channels", 2)
    if upsampling.byte_length() > 0:
        kw.put_text("upsampling", upsampling)
    if norm.byte_length() > 0:
        kw.put_text("norm", norm)
    kw.put_text("numeric_mode", "identical")
    return pb_new(String("UNet"), kw)


def _unet_refusal(size: List[Int], upsampling: String) raises -> String:
    var h = 0
    try:
        h = _unet(size, upsampling, String(""))
    except error:
        return String(error)
    pb_free(h)
    return String("")


def check_unet3d() raises:
    """test_sequential_layers3d test_unet3d_layers_and_fit and test_unet_2d_unchanged_and_3d_refusals."""
    var m = _unet(ints3(2, 4, 4), String(""), String(""))
    try:
        var want: List[String] = [
            "conv3d", "batch_norm", "relu", "conv3d", "batch_norm", "relu", "max_pool3d",
            "conv3d", "batch_norm", "relu", "conv3d", "batch_norm", "relu", "conv_transpose3d", "concat",
            "conv3d", "batch_norm", "relu", "conv3d", "batch_norm", "relu", "conv3d",
        ]
        names_are(layers_of(m), want, "UNet((2, 4, 4))")
        compile_ok(m, "dice_ce", "sgd", 0.05)
        var x = _vol(2, 32)
        var y = List[Float32](length=2 * 64, fill=Float32(0))
        for i in range(2):  # small-loop(2 volumes)
            for v in range(32):  # small-loop(32 voxels)
                var label = (i * 5 + v * 3) % 2
                y[i * 64 + label * 32 + v] = Float32(1)
        var kw = kw_int("epochs", 1)
        kw.put_int("batch_size", 2)
        kw.put_bool("shuffle", False)
        kw.put_int("seed", 0)
        var block = Block()
        accepted(pc_fit_refusal(m, x, 2, 32, 1, y, 64, List[Int32](), kw, block), "UNet dice_ce fit")
        var logits = predict(m, x, 2, 32, 1)
        require(len(logits) == 2 * 64 and all_finite(logits), "UNet logits are not (2, 64) finite")
    finally:
        pb_free(m)
    var t = _unet(ints3(2, 4, 4), String("trilinear"), String("instance"))
    try:
        var names = layers_of(t).names.copy()
        var up = False
        var inst = False
        for i in range(len(names)):  # small-loop(a model's layers)
            if names[i] == "upsample3d":
                up = True
            if names[i] == "instance_norm":
                inst = True
        require(up and inst, "UNet(trilinear, instance) has no upsample3d / instance_norm")
    finally:
        pb_free(t)
    var two = _unet(ints1(4), String(""), String(""))
    try:
        var names = layers_of(two).names.copy()
        var c2 = False
        var c3 = False
        for i in range(len(names)):  # small-loop(a model's layers)
            if names[i] == "conv2d":
                c2 = True
            if names[i] == "conv3d":
                c3 = True
        require(c2 and not c3, "the 2-D UNet is not conv2d only")
    finally:
        pb_free(two)
    refused_with(_unet_refusal(ints3(3, 4, 4), String("")), "multiples of 2**depth", "UNet((3, 4, 4))")
    refused_with(_unet_refusal(ints1(4), String("trilinear")), "'trilinear' is for a 3-D U-Net", "2-D trilinear")
    refused_with(_unet_refusal(ints3(2, 4, 4), String("bilinear")), "'transposed' or 'trilinear' for a 3-D U-Net",
                 "3-D bilinear")


def check_afno2d() raises:
    """test_sequential_afno2d test_public_name_and_defaults, test_construction_refusals, test_input_refusals and
    test_parameters_have_fourcastnets_shapes."""
    var a = seq_new(ints3(4, 6, 8))
    var b = seq_new(ints3(4, 6, 8))
    try:
        add_ok(a, "afno2d", kw_int("hidden_size", 8))
        var k = kw_int("hidden_size", 8)
        k.put_int("num_blocks", 8)
        k.put_float("sparsity_threshold", 0.01)
        k.put_int("hard_thresholding_fraction", 1)
        k.put_int("hidden_size_factor", 1)
        add_ok(b, "afno2d", k)
        require(same_model_layers(a, b), "afno2d(8) is not its explicit defaults")
        require(layers_of(a).names[0] == "afno2d", "afno2d's name")
    finally:
        pb_free(a)
        pb_free(b)
    var c0 = kw_int("hidden_size", 6)
    c0.put_int("num_blocks", 4)
    refused_with(_spec_refusal(String("AFNO2D"), c0), "should be divisible by num_blocks", "AFNO2D(6, 4)")
    var c1 = kw_int("hidden_size", 4)
    c1.put_int("num_blocks", 2)
    c1.put_float("hard_thresholding_fraction", 1.5)
    refused_with(_spec_refusal(String("AFNO2D"), c1), "hard_thresholding_fraction", "AFNO2D fraction 1.5")
    var c2 = kw_int("hidden_size", 4)
    c2.put_int("num_blocks", 2)
    c2.put_float("sparsity_threshold", -0.1)
    refused_with(_spec_refusal(String("AFNO2D"), c2), "sparsity_threshold", "AFNO2D sparsity -0.1")
    refused_with(_spec_refusal(String("AFNO2D"), kw_int("hidden_size", 0)), "hidden_size", "AFNO2D(0)")
    var c4 = kw_int("hidden_size", 4)
    c4.put_int("num_blocks", 2)
    c4.put_int("hidden_size_factor", 0)
    refused_with(_spec_refusal(String("AFNO2D"), c4), "hidden_size_factor", "AFNO2D factor 0")
    var i1 = seq_new(ints3(4, 6, 4))
    try:
        add_ok(i1, "afno2d", kw_int("hidden_size", 8))
        add0(i1, "flatten")
        add_ok(i1, "linear", kw_int("out_features",1))
        var said = String("")
        try:
            _ = _fit_once(i1, _vol(2, 96), 2, 96)
        except error:
            said = String(error)
        refused_with(said, "hidden_size=8 but its input has 4 channels", "afno2d(8) on 4 channels")
    finally:
        pb_free(i1)
    var i2 = seq_new(ints2(6, 4))
    try:
        var k = kw_int("hidden_size", 4)
        k.put_int("num_blocks", 2)
        add_ok(i2, "afno2d", k)
        add0(i2, "flatten")
        add_ok(i2, "linear", kw_int("out_features",1))
        var said = String("")
        try:
            _ = _fit_once(i2, _vol(2, 24), 2, 24)
        except error:
            said = String(error)
        refused_with(said, "height, width, hidden_size", "afno2d on a 2-D sample")
    finally:
        pb_free(i2)
    var p = seq_new(ints3(4, 6, 4))
    try:
        var k = kw_int("hidden_size", 4)
        k.put_int("num_blocks", 2)
        k.put_int("hidden_size_factor", 2)
        add_ok(p, "afno2d", k)
        add0(p, "flatten")
        add_ok(p, "linear", kw_int("out_features",1))
        _ = _fit_once(p, _vol(2, 96), 2, 96)
        require(same_ints(state_shape(p, "0.w1"), ints4(2, 2, 2, 4)), "0.w1")
        require(same_ints(state_shape(p, "0.b1"), ints3(2, 2, 4)), "0.b1")
        require(same_ints(state_shape(p, "0.w2"), ints4(2, 2, 4, 2)), "0.w2")
        require(same_ints(state_shape(p, "0.b2"), ints3(2, 2, 2)), "0.b2")
        require(all_finite(params_of(p)), "afno2d params_ not finite")
    finally:
        pb_free(p)


def _window_refusal(m: Int, x: List[Float32], vols: Int, shape: List[Int], kw: Kw) raises -> String:
    """sliding_window_inference(X, **kw) (its array block: X, roi_weight_map absent): the refusal words."""
    var block = Block()
    var full = List[Int](capacity=len(shape) + 1)
    full.append(vols)
    for k in range(len(shape)):  # small-loop(a volume's rank)
        full.append(shape[k])
    block.f32(x, full)
    block.absent()
    var none = List[Float32]()
    return pc_call_refusal(m, String("sliding_window_inference"), none, 0, 0, 0, kw, block)


def check_sliding_window() raises:
    """test_sequential_3d_infer test_sliding_window_refusals (the rows whose keyword the core form carries) and
    test_sliding_window_refuses_other_models_and_inputs."""
    var m = _unet(ints1(4), String(""), String(""))
    try:
        compile_ok(m, "dice_ce", "sgd", 0.05)
        var x = _vol(4, 16)
        var y = List[Float32](length=4 * 32, fill=Float32(0))
        for i in range(4):  # small-loop(4 images)
            for v in range(16):  # small-loop(16 pixels)
                y[i * 32 + ((i + v) % 2) * 16 + v] = Float32(1)
        var kw = kw_int("epochs", 1)
        kw.put_int("batch_size", 4)
        kw.put_bool("shuffle", False)
        var block = Block()
        accepted(pc_fit_refusal(m, x, 4, 16, 1, y, 32, List[Int32](), kw, block), "the UNet's fit")
        var X = List[Float32](length=36, fill=Float32(0))
        var shape = ints3(1, 6, 6)
        var keys: List[String] = ["roi_size", "overlap", "sigma_scale", "mode", "padding_mode", "dtype",
                                  "mirror_axes", "mirror_axes2", "sw_batch_size", "buffer_dim"]
        var words: List[String] = ["roi_size must equal", "overlap must be in [0, 1)", "sigma_scale",
                                   "mode must be one of", "padding_mode must be one of", "dtype must be",
                                   "mirror_axes must be spatial axes", "twice", "sw_batch_size",
                                   "buffer_dim must be an integer"]
        for c in range(len(keys)):  # small-loop(10 cases)
            var k = Kw()
            if c == 0:
                k.put_int("roi_size", 8)
            elif c == 1:
                k.put_float("overlap", 1.0)
            elif c == 2:
                k.put_float("sigma_scale", 0.0)
            elif c == 3:
                k.put_text("mode", "median")
            elif c == 4:
                k.put_text("padding_mode", "zeros")
            elif c == 5:
                k.put_text("dtype", "bfloat16")
            elif c == 6:
                put_ints(k, "mirror_axes", ints1(2))
            elif c == 7:
                put_ints(k, "mirror_axes", ints2(0, 0))
            elif c == 8:
                k.put_int("sw_batch_size", 0)
            else:
                k.put_text("buffer_dim", "x")
            refused_with(_window_refusal(m, X, 1, shape, k), words[c], "sliding_window " + keys[c])
        var two = List[Float32](length=72, fill=Float32(0))
        refused_with(_window_refusal(m, two, 1, ints3(2, 6, 6), Kw()), "n_volumes, 1,", "two channels")
    finally:
        pb_free(m)
    var unfit = _unet(ints1(4), String(""), String(""))
    try:
        refused_with(_window_refusal(unfit, List[Float32](length=36, fill=Float32(0)), 1, ints3(1, 6, 6), Kw()),
                     "fit", "an unfitted UNet")
    finally:
        pb_free(unfit)
    var v = seq_new(ints3(1, 4, 4))
    try:
        add0(v, "flatten")
        add_ok(v, "linear", kw_int("out_features",2))
        compile_ok(v, "mse", "adam", 0.001)
        fit_y(v, List[Float32](length=64, fill=Float32(0)), 4, 16, 1, List[Float32](length=8, fill=Float32(0)), 2, 1,
              0, 0)
        refused_with(_window_refusal(v, List[Float32](length=36, fill=Float32(0)), 1, ints3(1, 6, 6), Kw()),
                     "window", "a model that is not a segmentation model")
    finally:
        pb_free(v)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_conv3d_describe()
        elif which == 1:
            check_conv3d_refusals()
        elif which == 2:
            check_conv3d_fit()
        elif which == 3:
            check_3d_norms_flip()
        elif which == 4:
            check_layer_objects()
        elif which == 5:
            check_layers3d_fit()
        elif which == 6:
            check_unet3d()
        elif which == 7:
            check_afno2d()
        else:
            check_sliding_window()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = [
        "conv3d_describe", "conv3d_refusals", "conv3d_fit", "3d_norms_flip", "layer_objects", "layers3d_fit",
        "unet3d", "afno2d", "sliding_window",
    ]
    for k in range(len(names)):  # small-loop(9 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c layers3d"))
