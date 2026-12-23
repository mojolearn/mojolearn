# SPDX-License-Identifier: Apache-2.0
"""SEQUENTIAL'S LAYER METHODS AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09): the descriptions, PyTorch defaults,
refusals at add and at fit, state_dict names and checkpoint round trips of the activation, extra-activation,
convolution / pool / pad / upsample / shuffle, norm, log_softmax and coverage layers, from old tests with no successor
check (parity-audit-E, verdict MISSING): test_sequential_nn_activations_boundary, test_sequential_nn_extra_boundary,
test_sequential_nn_conv_boundary, test_sequential_norms_boundary, test_sequential_ctc (the log_softmax and
target_lengths rows), test_neural_coverage (the Sequential rows). The old tests are at 216b2387dc
(bindings/mojolearn/tests/<file>.py); each check names its old test and takes the old test's expected values and
`match=` words as its reference. Driven by name through checks/native_tests/parity_c_common.mojo (the member path of
the C library: sequence/sequential_member.mojo, admission autograd/sequential_admit.mojo).

  check_activation_describe      linear(4).leaky_relu(0.2).elu(0.5).prelu(3, init=0.1).mish().identity().hardswish()
                                 .hardsigmoid().prelu().flatten().linear(1): the names in order, leaky / elu floats,
                                 prelu (3, bits of float32 0.1) and the default prelu (1, bits of 0.25)
  check_activation_defaults      leaky_relu() 0.01, elu() 1.0, prelu() one slope (PyTorch's)
  check_activation_refusals      leaky_relu(nan), elu(inf), prelu(0), prelu(2.5), prelu(init=-1) in the old words
  check_prelu_fit                prelu(4) on 3 channels refused at fit; a fitted model's state_dict names 3.weight (3,)
                                 and 8.weight (1,), the slopes trained away from 0.1, a checkpoint round trip
  check_extra_names_describe     relu6 .. glu in order; hardtanh (-0.5, bits 0.5), celu 0.5, threshold (0.05, bits
                                 -0.25), softmin's dim 1
  check_extra_defaults           hardtanh() / celu() / hardshrink() / softshrink() / softmin() / glu() each fits
                                 finite; hardshrink() and hardshrink(0.5) give the same predictions
  check_extra_refusals           hardtanh(1, 1), hardtanh(nan, 1), celu(0), celu(inf), hardshrink(nan),
                                 softshrink(-0.1), threshold(inf, 0), softmin(1.5) at add; softmin(0), glu(3),
                                 linear(3).glu() when built
  check_glu_halves               linear(6).glu().flatten().linear(1): the head reads 3 x 3 values (3.weight has 9)
  check_conv_describe            conv_transpose1d / 2d argument words; adaptive pools, pads, upsample, pixel
                                 (un)shuffle, global_max_pool records and names
  check_conv_refusals_add        the old add-time refusals the core form can be given (16 of 16 less the two
                                 positional-signature rows)
  check_conv_refusals_fit        the nine fit-time refusals
  check_conv_round_trip          the shaped transposed-conv model: predict (16, 1) finite, state_dict shapes
                                 (2, 3, 3, 3), (3,), (3, 2, 2, 2) and no 6.bias, checkpoint and export round trips
  check_norms                    group_norm / instance_norm descriptions, the add and fit refusals, an untracked
                                 non-affine instance norm holding no tensors
  check_log_softmax              log_softmax(1) named; dim 0 / 3 / 1.5 refused; target_lengths without ctc refused; a
                                 sequence of log-probabilities under mse refused naming ctc
  check_coverage                 linear(2).sigmoid().avg_pool2d(2) records; a sigmoid head in (0, 1); avg_pool2d
                                 -> flatten -> linear predicts (4, 1); avg_pool2d(0) / stride 0 / add('nope') /
                                 dropout(1.5); at fit: no Linear layer, a kernel larger than the input, a bad permute

Light: fixtures of at most 32 rows and one or two epochs; serial (each check builds its own states).
"""
from std.memory import bitcast
from std.math import nan, inf
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_free, has_words, shown, same_texts
from native.parity_c_common import (
    Block, seq_new, add_ok, add0, add_refusal, compile_ok, compile_refusal, layers_of, Layers, names_are, state_dict,
    state_names, state_shape, params_of, predict, fit_y, fit_codes, fit_y_refusal, pc_fit_refusal, kw_int,
    kw_float, kw_text, kw_bool, kw_ints, put_ints, ints1, ints2, ints3, ints4, refused_with, accepted, all_finite,
    same64, same_ints, shown_ints, scratch_path, drop_file, save_model,
    load_model, grid, labels, field_at, field_values, shape_of, data_names, predict_field,
)


def _bits(x: Float64) -> Int:
    """The float32 bits of x as the description's int32 word."""
    return Int(bitcast[DType.int32](Float32(x)))


def _close(a: Float64, b: Float64) -> Bool:
    return abs(a - b) <= 1e-6 * (1.0 + abs(b))


def _x(n: Int, d: Int) -> List[Float32]:
    return grid(n * d, 7, 13, 8)


def _y(n: Int) -> List[Float32]:
    return grid(n, 5, 11, 16)


def _two(name: String, a: Float64, b: Float64, key_a: String, key_b: String) -> Kw:
    var kw = Kw()
    kw.put_float(key_a, a)
    kw.put_float(key_b, b)
    return kw^


def _activation_model() raises -> Int:
    """The old test's `_model()` (input_shape (3, 4))."""
    var m = seq_new(ints2(3, 4))
    add_ok(m, "linear", kw_int("out_features",4))
    add_ok(m, "leaky_relu", kw_float("negative_slope", 0.2))
    add_ok(m, "elu", kw_float("alpha", 0.5))
    var p = Kw()
    p.put_int("num_parameters", 3)
    p.put_float("init", 0.1)
    add_ok(m, "prelu", p)
    add0(m, "mish")
    add0(m, "identity")
    add0(m, "hardswish")
    add0(m, "hardsigmoid")
    add_ok(m, "prelu", Kw())
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("out_features",1))
    compile_ok(m, "mse", "adam", 0.01)
    return m


def check_activation_describe() raises:
    """test_sequential_nn_activations_boundary test_layers_describe_their_arguments."""
    var m = _activation_model()
    try:
        var l = layers_of(m)
        var want: List[String] = [
            "linear", "leaky_relu", "elu", "prelu", "mish", "identity", "hardswish", "hardsigmoid", "prelu",
            "flatten", "linear",
        ]
        names_are(l, want, "activations")
        require(_close(l.floats[1], 0.2), "leaky_relu's slope " + String(l.floats[1]))
        require(_close(l.floats[2], 0.5), "elu's alpha " + String(l.floats[2]))
        require(l.args[3][0] == 3 and l.args[3][1] == _bits(0.1), "prelu(3, init=0.1): " + shown_ints(l.args[3]))
        require(l.args[8][0] == 1 and l.args[8][1] == _bits(0.25), "prelu(): " + shown_ints(l.args[8]))
    finally:
        pb_free(m)


def check_activation_defaults() raises:
    """test_sequential_nn_activations_boundary test_pytorch_defaults: leaky_relu 0.01, elu 1.0, prelu 1 slope."""
    var m = seq_new(List[Int]())
    try:
        add_ok(m, "linear", kw_int("out_features",2))
        add_ok(m, "leaky_relu", Kw())
        add_ok(m, "elu", Kw())
        add_ok(m, "prelu", Kw())
        var l = layers_of(m)
        require(_close(l.floats[1], 0.01), "leaky_relu() slope " + String(l.floats[1]))
        require(_close(l.floats[2], 1.0), "elu() alpha " + String(l.floats[2]))
        require(l.args[3][0] == 1, "prelu() count " + String(l.args[3][0]))
    finally:
        pb_free(m)


def check_activation_refusals() raises:
    """test_sequential_nn_activations_boundary test_refusals_at_add (the rows the core form can be given; add with
    positional arguments and the Python arity are the adapter's signature)."""
    var m = seq_new(ints2(3, 4))
    try:
        add_ok(m, "linear", kw_int("out_features",4))
        refused_with(add_refusal(m, "leaky_relu", kw_float("negative_slope", nan[DType.float64]())),
                     "negative_slope must be a finite number", "leaky_relu(nan)")
        refused_with(add_refusal(m, "elu", kw_float("alpha", inf[DType.float64]())), "alpha must be a finite number",
                     "elu(inf)")
        refused_with(add_refusal(m, "prelu", kw_int("num_parameters", 0)), "num_parameters must be an integer",
                     "prelu(0)")
        refused_with(add_refusal(m, "prelu", kw_float("num_parameters", 2.5)), "num_parameters must be an integer",
                     "prelu(2.5)")
        refused_with(add_refusal(m, "prelu", kw_float("init", -1.0)), "init must be a finite number greater than -1",
                     "prelu(init=-1)")
        require(layers_of(m).count() == 1, "a refused layer was added")
    finally:
        pb_free(m)


def check_prelu_fit() raises:
    """test_sequential_nn_activations_boundary test_prelu_channels_must_match_the_first_axis,
    test_fit_trains_the_prelu_slopes_and_state_dict_names_them and test_checkpoint_round_trip."""
    var x = _x(32, 12)
    var y = _y(32)
    var bad = seq_new(ints2(3, 4))
    try:
        add_ok(bad, "linear", kw_int("out_features",4))
        add_ok(bad, "prelu", kw_int("num_parameters", 4))
        add0(bad, "flatten")
        add_ok(bad, "linear", kw_int("out_features",1))
        compile_ok(bad, "mse", "adam", 0.001)
        refused_with(fit_y_refusal(bad, x, 32, 12, 1, y, 1), "num_parameters must be 1 or the input's channels",
                     "prelu(4) on 3 channels")
    finally:
        pb_free(bad)
    var m = _activation_model()
    var path = scratch_path("act.ckpt")
    try:
        fit_y(m, x, 32, 12, 1, y, 1, 3, 8, 0)
        require(same_ints(state_shape(m, "3.weight"), ints1(3)), "3.weight shape")
        require(same_ints(state_shape(m, "8.weight"), ints1(1)), "8.weight shape")
        var fields = state_dict(m)
        var slopes = field_values(fields, "3.weight")
        var moved = False
        for k in range(len(slopes)):  # small-loop(3 slopes)
            if abs(slopes[k] - Float64(Float32(0.1))) > 1e-7:
                moved = True
        require(moved, "the PReLU slopes did not train: " + shown(slopes))
        var params = params_of(m)
        var pred = predict(m, x, 32, 12, 1)
        require(all_finite(params) and all_finite(pred), "params_ / predict not finite")
        save_model(m, path)
        var back = load_model(path)
        try:
            names_are(layers_of(back), layers_of(m).names, "the checkpoint's layers")
            require(same64(params_of(back), params), "the checkpoint's params_ differ")
            require(same64(predict(back, x, 32, 12, 1), pred), "the checkpoint predicts other bits")
        finally:
            pb_free(back)
    finally:
        pb_free(m)
        drop_file(path)


def _extra_model() raises -> Int:
    """test_sequential_nn_extra_boundary `_model()`."""
    var m = seq_new(ints2(3, 4))
    add_ok(m, "linear", kw_int("out_features",8))
    add0(m, "relu6")
    add_ok(m, "hardtanh", _two("hardtanh", -0.5, 0.5, "min_val", "max_val"))
    add_ok(m, "linear", kw_int("out_features",8))
    add0(m, "selu")
    add_ok(m, "celu", kw_float("alpha", 0.5))
    add0(m, "softsign")
    add_ok(m, "linear", kw_int("out_features",8))
    add0(m, "tanhshrink")
    add0(m, "logsigmoid")
    add_ok(m, "linear", kw_int("out_features",8))
    add_ok(m, "hardshrink", kw_float("lambd", 0.1))
    add_ok(m, "linear", kw_int("out_features",8))
    add_ok(m, "softshrink", kw_float("lambd", 0.1))
    add_ok(m, "threshold", _two("threshold", 0.05, -0.25, "threshold", "value"))
    add_ok(m, "linear", kw_int("out_features",8))
    add_ok(m, "softmin", kw_int("dim", 1))
    add_ok(m, "glu", Kw())
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("out_features",1))
    compile_ok(m, "mse", "adam", 0.01)
    return m


def check_extra_names_describe() raises:
    """test_sequential_nn_extra_boundary test_layers_are_named_in_order and test_layers_describe_their_arguments."""
    var m = _extra_model()
    try:
        var l = layers_of(m)
        var want: List[String] = [
            "linear", "relu6", "hardtanh", "linear", "selu", "celu", "softsign", "linear", "tanhshrink", "logsigmoid",
            "linear", "hardshrink", "linear", "softshrink", "threshold", "linear", "softmin", "glu", "flatten",
            "linear",
        ]
        names_are(l, want, "extra activations")
        require(_close(l.floats[2], -0.5) and l.args[2][1] == _bits(0.5), "hardtanh(-0.5, 0.5)")
        require(_close(l.floats[5], 0.5), "celu(0.5)")
        require(_close(l.floats[14], 0.05) and l.args[14][1] == _bits(-0.25), "threshold(0.05, -0.25)")
        require(l.args[16][0] == 1, "softmin's dim")
    finally:
        pb_free(m)


def _one_extra(method: String, kw: Kw) raises -> List[Float64]:
    """linear(4).<method>(**kw).flatten().linear(1) fitted one epoch (batch 8, no shuffle): its predictions."""
    var x = _x(32, 12)
    var y = _y(32)
    var m = seq_new(ints2(3, 4))
    try:
        add_ok(m, "linear", kw_int("out_features",4))
        add_ok(m, method, kw)
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        compile_ok(m, "mse", "adam", 0.001)
        var fk = Kw()
        fk.put_int("epochs", 1)
        fk.put_int("batch_size", 8)
        fk.put_bool("shuffle", False)
        fk.put_int("seed", 0)
        var block = Block()
        var said = pc_fit_refusal(m, x, 32, 12, 1, y, 1, List[Int32](), fk, block)
        accepted(said, method + "() with its defaults")
        require(all_finite(params_of(m)), method + "(): params_ not finite")
        return predict(m, x, 32, 12, 1)
    finally:
        pb_free(m)


def check_extra_defaults() raises:
    """test_sequential_nn_extra_boundary test_defaults_fit (the method forms; the add-by-name forms are a product gap
    of the C form: checks-c-RESULT.md) and test_method_and_name_defaults_agree (hardshrink() == hardshrink(0.5))."""
    var methods: List[String] = ["hardtanh", "celu", "hardshrink", "softshrink", "softmin", "glu"]
    for k in range(len(methods)):  # small-loop(6 layers)
        _ = _one_extra(methods[k], Kw())
    var plain = _one_extra(String("hardshrink"), Kw())
    var given = _one_extra(String("hardshrink"), kw_float("lambd", 0.5))
    require(same64(plain, given), "hardshrink() and hardshrink(0.5) predict different bits")


def check_extra_refusals() raises:
    """test_sequential_nn_extra_boundary test_refusals_at_add (the core-form rows) and
    test_refusals_when_the_model_is_built (softmin(0), glu(3), linear(3).glu(); threshold needs both values)."""
    var m = seq_new(ints2(3, 4))
    try:
        add_ok(m, "linear", kw_int("out_features",4))
        refused_with(add_refusal(m, "hardtanh", _two("", 1.0, 1.0, "min_val", "max_val")),
                     "max_val must be greater than min_val", "hardtanh(1, 1)")
        refused_with(add_refusal(m, "hardtanh", _two("", nan[DType.float64](), 1.0, "min_val", "max_val")),
                     "must be finite numbers", "hardtanh(nan, 1)")
        refused_with(add_refusal(m, "celu", kw_float("alpha", 0.0)), "alpha must not be 0", "celu(0)")
        refused_with(add_refusal(m, "celu", kw_float("alpha", inf[DType.float64]())), "alpha must be a finite number",
                     "celu(inf)")
        refused_with(add_refusal(m, "hardshrink", kw_float("lambd", nan[DType.float64]())),
                     "lambd must be a finite number", "hardshrink(nan)")
        refused_with(add_refusal(m, "softshrink", kw_float("lambd", -0.1)), "lambd must be 0 or greater",
                     "softshrink(-0.1)")
        refused_with(add_refusal(m, "threshold", _two("", inf[DType.float64](), 0.0, "threshold", "value")),
                     "must be finite numbers", "threshold(inf, 0)")
        refused_with(add_refusal(m, "softmin", kw_float("dim", 1.5)), "dim must be an integer axis", "softmin(1.5)")
        refused_with(add_refusal(m, "threshold", kw_float("threshold", 0.1)), "value", "threshold(0.1) without value")
    finally:
        pb_free(m)
    var x = _x(32, 12)
    var y = _y(32)
    var cases: List[String] = ["softmin0", "glu3", "glu_odd"]
    var words: List[String] = ["dim 0 is the batch axis", "is not an axis", "must have an even length"]
    for c in range(len(cases)):  # small-loop(3 cases)
        var b = seq_new(ints2(3, 4))
        try:
            add_ok(b, "linear", kw_int("out_features",4))
            if cases[c] == "softmin0":
                add_ok(b, "softmin", kw_int("dim", 0))
            elif cases[c] == "glu3":
                add_ok(b, "glu", kw_int("dim", 3))
            else:
                add_ok(b, "linear", kw_int("out_features",3))
                add_ok(b, "glu", Kw())
            add0(b, "flatten")
            add_ok(b, "linear", kw_int("out_features",1))
            compile_ok(b, "mse", "adam", 0.001)
            refused_with(fit_y_refusal(b, x, 32, 12, 1, y, 1), words[c], cases[c] + " when built")
        finally:
            pb_free(b)


def check_glu_halves() raises:
    """test_sequential_nn_extra_boundary test_glu_halves_its_axis: linear(6).glu() leaves (3, 3) a sample, so the
    head's weight holds 3 x 3 values."""
    var x = _x(32, 12)
    var y = _y(32)
    var m = seq_new(ints2(3, 4))
    try:
        add_ok(m, "linear", kw_int("out_features",6))
        add_ok(m, "glu", Kw())
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        compile_ok(m, "mse", "adam", 0.001)
        fit_y(m, x, 32, 12, 1, y, 1, 1, 8, 0)
        var s = state_shape(m, "3.weight")
        var count = 1
        for k in range(len(s)):  # small-loop(a weight's rank)
            count *= s[k]
        require(count == 9, "glu's head weight " + shown_ints(s) + ", want 9 values")
    finally:
        pb_free(m)


def check_extra_round_trip() raises:
    """test_sequential_nn_extra_boundary test_checkpoint_round_trip."""
    var x = _x(32, 12)
    var y = _y(32)
    var m = _extra_model()
    var path = scratch_path("extra.ckpt")
    try:
        fit_y(m, x, 32, 12, 1, y, 1, 2, 8, 0)
        save_model(m, path)
        var back = load_model(path)
        try:
            names_are(layers_of(back), layers_of(m).names, "the checkpoint's layers")
            require(same64(params_of(back), params_of(m)), "the checkpoint's params_ differ")
            require(same64(predict(back, x, 32, 12, 1), predict(m, x, 32, 12, 1)), "the checkpoint predicts others")
        finally:
            pb_free(back)
    finally:
        pb_free(m)
        drop_file(path)


def check_conv_describe() raises:
    """test_sequential_nn_conv_boundary test_conv_transpose_describes_its_arguments and
    test_pools_pads_upsample_shuffle_describe_their_arguments (adaptive_avg_pool2d((3, None)) is given as (3, 3):
    a tuple holding None has no C value form)."""
    var m = seq_new(ints2(4, 8))
    try:
        var k = Kw()
        k.put_int("out_channels", 6)
        k.put_int("kernel_size", 3)
        k.put_int("stride", 2)
        k.put_int("padding", 1)
        k.put_int("output_padding", 1)
        k.put_int("groups", 2)
        k.put_bool("bias", False)
        k.put_int("dilation", 2)
        add_ok(m, "conv_transpose1d", k)
        var l = layers_of(m)
        require(l.names[0] == "conv_transpose1d", "conv_transpose1d's name " + l.names[0])
        var want: List[Int] = [6, 3, 2, 1, 1, 4]
        require(same_ints(l.args[0], want), "conv_transpose1d's arguments " + shown_ints(l.args[0]))
        require(l.floats[0] == 2.0, "conv_transpose1d's dilation " + String(l.floats[0]))
    finally:
        pb_free(m)
    var m2 = seq_new(ints3(2, 4, 4))
    try:
        var k = Kw()
        k.put_int("out_channels", 3)
        k.put_int("kernel_size", 4)
        k.put_int("stride", 2)
        k.put_int("padding", 1)
        add_ok(m2, "conv_transpose2d", k)
        var want: List[Int] = [3, 4, 2, 1, 0, 3]
        require(same_ints(layers_of(m2).args[0], want), "conv_transpose2d's arguments")
    finally:
        pb_free(m2)
    var p = seq_new(ints3(4, 6, 6))
    try:
        add_ok(p, "adaptive_avg_pool2d", kw_ints("output_size", ints2(3, 3)))
        add_ok(p, "adaptive_max_pool2d", kw_int("output_size", 2))
        add_ok(p, "zero_pad2d", kw_ints("padding", ints4(1, 2, 3, 4)))
        var cp = kw_int("padding", 1)
        cp.put_float("value", 0.5)
        add_ok(p, "constant_pad2d", cp)
        add_ok(p, "reflection_pad2d", kw_int("padding", 1))
        add_ok(p, "replication_pad2d", kw_ints("padding", ints4(0, 1, 1, 0)))
        var up = kw_int("scale_factor", 2)
        up.put_text("mode", "bilinear")
        up.put_bool("align_corners", True)
        add_ok(p, "upsample", up)
        add_ok(p, "upsample", kw_ints("size", ints2(5, 7)))
        add_ok(p, "pixel_unshuffle", kw_int("downscale_factor", 1))
        add_ok(p, "pixel_shuffle", kw_int("upscale_factor", 1))
        add0(p, "global_max_pool")
        add_ok(p, "linear", kw_int("out_features",1))
        var l = layers_of(p)
        var want: List[String] = [
            "adaptive_avg_pool2d", "adaptive_max_pool2d", "constant_pad", "constant_pad", "reflection_pad",
            "replication_pad", "upsample", "upsample", "pixel_shuffle", "pixel_shuffle", "global_max_pool", "linear",
        ]
        names_are(l, want, "pools / pads / upsample / shuffle")
        require(l.args[0][0] == 3 and l.args[0][1] == 3, "adaptive_avg_pool2d((3, 3))")
        require(l.args[1][0] == 2 and l.args[1][1] == 2, "adaptive_max_pool2d(2)")
        var zp: List[Int] = [1, 2, 3, 4, 2, 0]
        require(same_ints(l.args[2], zp), "zero_pad2d((1, 2, 3, 4)) " + shown_ints(l.args[2]))
        var cpw: List[Int] = [1, 1, 1, 1, 2, 0]
        require(same_ints(l.args[3], cpw) and l.floats[3] == 0.5, "constant_pad2d(1, 0.5)")
        require(l.args[6][0] == 0 and l.args[6][1] == 0 and l.args[6][2] == 2 and l.args[6][3] == 1
                and l.floats[6] == 2.0, "upsample(scale_factor=2, bilinear, align_corners) " + shown_ints(l.args[6]))
        require(l.args[7][0] == 5 and l.args[7][1] == 7 and l.args[7][2] == 0 and l.args[7][3] == 0,
                "upsample(size=(5, 7))")
        require(l.args[8][0] == 1 and l.args[8][1] == 1 and l.args[9][0] == 1 and l.args[9][1] == 0,
                "pixel_unshuffle(1) / pixel_shuffle(1)")
    finally:
        pb_free(p)
    var one = seq_new(ints2(2, 9))
    try:
        add_ok(one, "adaptive_max_pool1d", kw_int("output_size", 3))
        add_ok(one, "reflection_pad1d", kw_ints("padding", ints2(1, 2)))
        var up = kw_int("size", 12)
        up.put_text("mode", "linear")
        add_ok(one, "upsample", up)
        var l = layers_of(one)
        var rp: List[Int] = [1, 2, 0, 0, 1, 0]
        require(same_ints(l.args[1], rp), "reflection_pad1d((1, 2)) " + shown_ints(l.args[1]))
        require(l.args[2][0] == 12 and l.args[2][1] == 12 and l.args[2][2] == 1, "upsample(size=12, linear)")
    finally:
        pb_free(one)


def check_conv_refusals_add() raises:
    """test_sequential_nn_conv_boundary test_refusals_at_add (zero_pad1d(value=) and global_max_pool(1) are the
    Python signature's TypeErrors)."""
    var m = seq_new(ints3(4, 6, 6))
    try:
        var a = Kw()
        a.put_int("out_channels", 4)
        a.put_int("kernel_size", 3)
        a.put_int("stride", 2)
        a.put_int("output_padding", 2)
        refused_with(add_refusal(m, "conv_transpose2d", a), "output_padding", "conv_transpose2d output_padding 2")
        var g = Kw()
        g.put_int("out_channels", 4)
        g.put_int("kernel_size", 3)
        g.put_int("groups", 3)
        refused_with(add_refusal(m, "conv_transpose2d", g), "groups", "conv_transpose2d groups 3")
        var both = kw_int("size", 4)
        both.put_int("scale_factor", 2)
        refused_with(add_refusal(m, "upsample", both), "either size or scale_factor", "upsample(size, scale_factor)")
        refused_with(add_refusal(m, "upsample", Kw()), "either size or scale_factor", "upsample()")
        var al = kw_int("scale_factor", 2)
        al.put_bool("align_corners", True)
        refused_with(add_refusal(m, "upsample", al), "align_corners", "upsample(align_corners, nearest)")
        var bc = kw_int("scale_factor", 2)
        bc.put_text("mode", "bicubic")
        refused_with(add_refusal(m, "upsample", bc), "mode", "upsample(mode='bicubic')")
        refused_with(add_refusal(m, "upsample", kw_float("scale_factor", -1.0)), "scale_factor",
                     "upsample(scale_factor=-1)")
        refused_with(add_refusal(m, "reflection_pad2d", kw_int("padding", -1)), "non-negative", "reflection_pad2d(-1)")
        refused_with(add_refusal(m, "replication_pad2d", kw_ints("padding", ints2(1, 2))), "tuple of 4",
                     "replication_pad2d((1, 2))")
        refused_with(add_refusal(m, "constant_pad1d", kw_int("padding", 2)), "missing", "constant_pad1d(2)")
        var cv = kw_int("padding", 1)
        cv.put_text("value", "a")
        refused_with(add_refusal(m, "constant_pad2d", cv), "value must be a number", "constant_pad2d(1, 'a')")
        refused_with(add_refusal(m, "pixel_shuffle", kw_int("upscale_factor", 0)), "upscale_factor",
                     "pixel_shuffle(0)")
        refused_with(add_refusal(m, "adaptive_avg_pool2d", kw_ints("output_size", ints3(2, 3, 4))), "pair",
                     "adaptive_avg_pool2d((2, 3, 4))")
        var none = Kw()
        none.put_none("output_size")
        refused_with(add_refusal(m, "adaptive_max_pool1d", none), "output_size", "adaptive_max_pool1d(None)")
        require(layers_of(m).count() == 0, "a refused layer was added")
    finally:
        pb_free(m)


def _fit_built(shape: List[Int], which: Int) raises -> String:
    """test_sequential_nn_conv_boundary test_refusals_at_fit case `which`: build(Sequential(input_shape=shape))
    .flatten().linear(1).compile() fitted on zeros (4,) + shape: the refusal words."""
    var m = seq_new(shape)
    var d = 1
    for k in range(len(shape)):  # small-loop(a sample's rank)
        d *= shape[k]
    try:
        if which == 0:
            add_ok(m, "reflection_pad2d", kw_int("padding", 3))
        elif which == 1:
            add_ok(m, "pixel_shuffle", kw_int("upscale_factor", 2))
        elif which == 2:
            add_ok(m, "pixel_unshuffle", kw_int("downscale_factor", 2))
        elif which == 3:
            var u = kw_int("scale_factor", 2)
            u.put_text("mode", "linear")
            add_ok(m, "upsample", u)
        elif which == 4:
            var u = kw_int("scale_factor", 2)
            u.put_text("mode", "bilinear")
            add_ok(m, "upsample", u)
        elif which == 5:
            add_ok(m, "adaptive_max_pool1d", kw_int("output_size", 2))
        elif which == 6:
            var c = kw_int("out_channels", 2)
            c.put_int("kernel_size", 3)
            add_ok(m, "conv_transpose2d", c)
        elif which == 7:
            var c = kw_int("out_channels", 2)
            c.put_int("kernel_size", 3)
            c.put_int("groups", 2)
            add_ok(m, "conv_transpose1d", c)
        else:
            add_ok(m, "reflection_pad2d", kw_int("padding", 1))
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        compile_ok(m, "mse", "adam", 0.001)
        var x = List[Float32](length=4 * d, fill=Float32(0))
        var y = List[Float32](length=4, fill=Float32(0))
        return fit_y_refusal(m, x, 4, d, 1, y, 1)
    finally:
        pb_free(m)


def check_conv_refusals_fit() raises:
    """test_sequential_nn_conv_boundary test_refusals_at_fit (its nine cases, the old words)."""
    refused_with(_fit_built(ints3(2, 3, 3), 0), "smaller than the padded dimension", "reflection_pad2d(3) on 3 x 3")
    refused_with(_fit_built(ints3(3, 4, 4), 1), "divisible by upscale_factor", "pixel_shuffle(2) on 3 channels")
    refused_with(_fit_built(ints3(2, 3, 5), 2), "divisible by downscale_factor", "pixel_unshuffle(2) on 3 x 5")
    refused_with(_fit_built(ints3(2, 4, 4), 3), "linear", "upsample linear on a 2-D sample")
    refused_with(_fit_built(ints2(2, 8), 4), "bilinear", "upsample bilinear on a 1-D sample")
    refused_with(_fit_built(ints3(2, 4, 4), 5), "AdaptiveMaxPool1d", "adaptive_max_pool1d on a 2-D sample")
    refused_with(_fit_built(ints2(2, 8), 6), "ConvTranspose2d", "conv_transpose2d on a 1-D sample")
    refused_with(_fit_built(ints2(3, 8), 7), "groups", "conv_transpose1d groups 2 on 3 channels")
    refused_with(_fit_built(ints2(2, 8), 8), "ReflectionPad", "reflection_pad2d on a 1-D sample")


def _conv_model() raises -> Int:
    """test_sequential_nn_conv_boundary `_fitted` (unfitted)."""
    var m = seq_new(ints3(2, 4, 4))
    var a = kw_int("out_channels", 3)
    a.put_int("kernel_size", 3)
    a.put_int("stride", 2)
    a.put_int("padding", 1)
    a.put_int("output_padding", 1)
    add_ok(m, "conv_transpose2d", a)
    add0(m, "tanh")
    add_ok(m, "reflection_pad2d", kw_int("padding", 1))
    var u = kw_float("scale_factor", 0.5)
    u.put_text("mode", "bilinear")
    add_ok(m, "upsample", u)
    add_ok(m, "pixel_unshuffle", kw_int("downscale_factor", 1))
    add_ok(m, "adaptive_max_pool2d", kw_int("output_size", 3))
    var b = kw_int("out_channels", 2)
    b.put_int("kernel_size", 2)
    b.put_bool("bias", False)
    add_ok(m, "conv_transpose2d", b)
    add0(m, "global_max_pool")
    add_ok(m, "linear", kw_int("out_features",1))
    compile_ok(m, "mse", "adam", 0.01)
    return m


def check_conv_round_trip() raises:
    """test_sequential_nn_conv_boundary test_fit_predict_and_state_dict_round_trip (shapes and keys) and
    test_checkpoint_and_export_of_a_shaped_model_round_trip."""
    var x = _x(16, 32)
    var y = _y(16)
    var m = _conv_model()
    var ckpt = scratch_path("nn_conv.ckpt")
    var mlx = scratch_path("nn_conv.mlx")
    try:
        var kw = Kw()
        kw.put_int("epochs", 2)
        kw.put_int("batch_size", 8)
        kw.put_bool("shuffle", False)
        kw.put_int("seed", 0)
        var block = Block()
        accepted(pc_fit_refusal(m, x, 16, 32, 1, y, 1, List[Int32](), kw, block), "the shaped conv model's fit")
        var pred = predict(m, x, 16, 32, 1)
        require(len(pred) == 16 and all_finite(pred), "predict is not 16 finite values")
        require(same_ints(state_shape(m, "0.weight"), ints4(2, 3, 3, 3)), "0.weight (in, out / groups, k, k)")
        require(same_ints(state_shape(m, "0.bias"), ints1(3)), "0.bias")
        require(same_ints(state_shape(m, "6.weight"), ints4(3, 2, 2, 2)), "6.weight")
        var names = state_names(m)
        for i in range(len(names)):  # small-loop(a model's tensors)
            require(names[i] != "6.bias", "bias=False holds a 6.bias")
        save_model(m, ckpt)
        var back = load_model(ckpt)
        try:
            names_are(layers_of(back), layers_of(m).names, "the checkpoint's layers")
            require(same64(params_of(back), params_of(m)), "the checkpoint's params_ differ")
            require(same64(predict(back, x, 16, 32, 1), pred), "the checkpoint predicts other bits")
        finally:
            pb_free(back)
        save_model(m, mlx, False)
        var loaded = load_model(mlx)
        try:
            names_are(layers_of(loaded), layers_of(m).names, "the export's layers")
            require(same64(predict(loaded, x, 16, 32, 1), pred), "the export predicts other bits")
        finally:
            pb_free(loaded)
    finally:
        pb_free(m)
        drop_file(ckpt)
        drop_file(mlx)


def check_norms() raises:
    """test_sequential_norms_boundary test_norms_describe_their_arguments, test_norm_refusals_at_add,
    test_norm_refusals_at_fit and test_untracked_instance_norm_without_affine_has_no_tensors."""
    var m = seq_new(ints2(4, 8))
    try:
        var g = kw_int("num_groups", 2)
        g.put_int("num_channels", 4)
        g.put_float("eps", 1e-3)
        g.put_bool("affine", False)
        add_ok(m, "group_norm", g)
        var i = kw_int("num_features", 4)
        i.put_float("momentum", 0.25)
        i.put_bool("affine", True)
        i.put_bool("track_running_stats", True)
        add_ok(m, "instance_norm1d", i)
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",2))
        var l = layers_of(m)
        var want: List[String] = ["group_norm", "instance_norm", "flatten", "linear"]
        names_are(l, want, "norms")
        var gw: List[Int] = [2, 4, 0, 0, 0, 0]
        require(same_ints(l.args[0], gw) and _close(l.floats[0], 1e-3), "group_norm(2, 4, eps=1e-3, affine=False)")
        require(l.args[1][0] == 4 and l.args[1][2] == 1 and l.args[1][3] == 1 and l.args[1][4] == 1
                and l.args[1][1] == _bits(0.25), "instance_norm1d(4, momentum=0.25, ...) " + shown_ints(l.args[1]))
    finally:
        pb_free(m)
    var m2 = seq_new(ints3(2, 3, 3))
    try:
        add_ok(m2, "instance_norm2d", kw_int("num_features", 2))
        var layers = layers_of(m2)
        ref a = layers.args[0]
        require(a[2] == 2 and a[3] == 0 and a[4] == 0, "instance_norm2d(2) defaults " + shown_ints(a))
    finally:
        pb_free(m2)
    var r = seq_new(ints2(4, 8))
    try:
        var g = kw_int("num_groups", 3)
        g.put_int("num_channels", 4)
        refused_with(add_refusal(r, "group_norm", g), "divisible", "group_norm(3, 4)")
        var e = kw_int("num_groups", 2)
        e.put_int("num_channels", 4)
        e.put_float("eps", 0.0)
        refused_with(add_refusal(r, "group_norm", e), "eps", "group_norm eps 0")
        var mo = kw_int("num_features", 4)
        mo.put_float("momentum", 1.5)
        refused_with(add_refusal(r, "instance_norm1d", mo), "momentum", "instance_norm1d momentum 1.5")
        var mn = kw_int("num_features", 4)
        mn.put_none("momentum")
        refused_with(add_refusal(r, "instance_norm1d", mn), "momentum=None", "instance_norm1d momentum None")
        var ne = kw_int("num_features", 4)
        ne.put_float("eps", -1.0)
        refused_with(add_refusal(r, "instance_norm1d", ne), "eps", "instance_norm1d eps -1")
    finally:
        pb_free(r)
    var shapes: List[List[Int]] = [ints2(4, 8), ints2(4, 8), ints2(4, 1), ints2(4, 8)]
    var words: List[String] = ["num_channels", "num_features", "more than 1 spatial element",
                               "(channels, height, width)"]
    for c in range(4):  # small-loop(4 cases)
        var b = seq_new(shapes[c])
        var d = shapes[c][0] * shapes[c][1]
        try:
            if c == 0:
                var g = kw_int("num_groups", 2)
                g.put_int("num_channels", 6)
                add_ok(b, "group_norm", g)
            elif c == 1:
                add_ok(b, "instance_norm1d", kw_int("num_features", 3))
            elif c == 2:
                add_ok(b, "instance_norm1d", kw_int("num_features", 4))
            else:
                add_ok(b, "instance_norm2d", kw_int("num_features", 4))
            add0(b, "flatten")
            add_ok(b, "linear", kw_int("out_features",1))
            compile_ok(b, "mse", "adam", 0.001)
            var x = List[Float32](length=4 * d, fill=Float32(0))
            var y = List[Float32](length=4, fill=Float32(0))
            refused_with(fit_y_refusal(b, x, 4, d, 1, y, 1), words[c], "norm fit case " + String(c))
        finally:
            pb_free(b)
    var u = seq_new(ints2(2, 8))
    try:
        add_ok(u, "instance_norm1d", kw_int("num_features", 2))
        add0(u, "flatten")
        add_ok(u, "linear", kw_int("out_features",1))
        compile_ok(u, "mse", "adam", 0.001)
        var x = _x(8, 16)
        var y = List[Float32](length=8, fill=Float32(0))
        fit_y(u, x, 8, 16, 1, y, 1, 1, 0, 0)
        var names = state_names(u)
        var want: List[String] = ["2.weight", "2.bias"]
        require(same_texts(names, want), "an untracked non-affine instance norm holds tensors")
    finally:
        pb_free(u)


def check_log_softmax() raises:
    """test_sequential_ctc test_log_softmax_is_admitted_and_named, test_log_softmax_refuses_a_bad_dim,
    test_target_lengths_refused_without_ctc and test_a_sequence_of_log_probabilities_takes_ctc."""
    var m = seq_new(ints2(3, 5))
    try:
        add_ok(m, "linear", kw_int("out_features",4))
        add_ok(m, "log_softmax", kw_int("dim", 1))
        var l = layers_of(m)
        require(l.names[l.count() - 1] == "log_softmax", "log_softmax(1)'s name " + l.names[l.count() - 1])
    finally:
        pb_free(m)
    var x = List[Float32](length=2 * 15, fill=Float32(0))
    var y = List[Float32](length=2, fill=Float32(0))
    var dims: List[Int] = [0, 3]
    var words: List[String] = ["batch axis", "not an axis"]
    for c in range(2):  # small-loop(2 cases)
        var b = seq_new(ints2(3, 5))
        try:
            add_ok(b, "log_softmax", kw_int("dim", dims[c]))
            add0(b, "flatten")
            add_ok(b, "linear", kw_int("out_features",1))
            compile_ok(b, "mse", "adam", 0.001)
            refused_with(fit_y_refusal(b, x, 2, 15, 1, y, 1), words[c], "log_softmax(" + String(dims[c]) + ")")
        finally:
            pb_free(b)
    var f = seq_new(ints2(3, 5))
    try:
        refused_with(add_refusal(f, "log_softmax", kw_float("dim", 1.5)), "integer", "log_softmax(1.5)")
    finally:
        pb_free(f)
    var t = seq_new(List[Int]())
    try:
        add_ok(t, "linear", kw_int("out_features",1))
        compile_ok(t, "mse", "adam", 0.001)
        var xt = _x(8, 4)
        var yt = List[Float32](length=8, fill=Float32(0))
        var kw = kw_int("epochs", 1)
        var block = Block()
        block.absent()
        block.i64(List[Int](length=8, fill=1), ints1(8))
        refused_with(pc_fit_refusal(t, xt, 8, 4, 1, yt, 1, List[Int32](), kw, block), "ctc",
                     "fit(target_lengths=) under mse")
    finally:
        pb_free(t)
    var s = seq_new(ints2(8, 4))
    try:
        add_ok(s, "linear", kw_int("out_features",4))
        add_ok(s, "log_softmax", Kw())
        compile_ok(s, "mse", "adam", 0.001)
        var xs = _x(24, 32)
        var ys = List[Float32](length=24 * 32, fill=Float32(0))
        var kw = kw_int("epochs", 1)
        var block = Block()
        refused_with(pc_fit_refusal(s, xs, 24, 32, 1, ys, 32, List[Int32](), kw, block), "ctc",
                     "a sequence of log-probabilities under mse")
    finally:
        pb_free(s)


def check_coverage() raises:
    """test_neural_coverage test_sequential_layers_sigmoid_and_avg_pool2d, test_sequential_layer_arguments_refused_by_name
    (the core-form rows) and test_sequential_refuses_bad_layer_stacks_at_fit."""
    var m = seq_new(List[Int]())
    try:
        add_ok(m, "linear", kw_int("out_features",2))
        add0(m, "sigmoid")
        add_ok(m, "avg_pool2d", kw_int("kernel_size", 2))
        var l = layers_of(m)
        var want: List[String] = ["linear", "sigmoid", "avg_pool2d"]
        names_are(l, want, "linear / sigmoid / avg_pool2d")
        require(l.args[0][0] == 2 and l.args[0][1] == 1 and l.floats[0] == 0.0, "linear(2)'s tuple")
        require(l.args[1][0] == 0 and l.args[1][1] == 0, "sigmoid's tuple")
        var pool: List[Int] = [2, 2, 0, 0, 0, 0]
        require(same_ints(l.args[2], pool), "avg_pool2d(2)'s arguments " + shown_ints(l.args[2]))
    finally:
        pb_free(m)
    var s = seq_new(List[Int]())
    try:
        add_ok(s, "linear", kw_int("out_features",1))
        add0(s, "sigmoid")
        compile_ok(s, "mse", "adam", 0.001)
        var x = _x(8, 3)
        fit_y(s, x, 8, 3, 1, List[Float32](length=8, fill=Float32(0)), 1, 1, 0, 0)
        var p = predict(s, x, 8, 3, 1)
        require(len(p) == 8, "the sigmoid head's predict is not (8, 1)")
        for i in range(8):  # small-loop(8 rows)
            require(p[i] > 0.0 and p[i] < 1.0, "a sigmoid output outside (0, 1): " + String(p[i]))
    finally:
        pb_free(s)
    var net = seq_new(ints3(1, 4, 4))
    try:
        add_ok(net, "avg_pool2d", kw_int("kernel_size", 2))
        add0(net, "flatten")
        add_ok(net, "linear", kw_int("out_features",1))
        compile_ok(net, "mse", "adam", 0.001)
        var images = List[Float32](length=64, fill=Float32(0))
        for i in range(64):  # small-loop(fixture)
            images[i] = Float32(i)
        fit_y(net, images, 4, 16, 1, List[Float32](length=4, fill=Float32(0)), 1, 1, 0, 0)
        require(len(predict(net, images, 4, 16, 1)) == 4, "avg_pool2d -> flatten -> linear predict is not (4, 1)")
    finally:
        pb_free(net)
    var r = seq_new(List[Int]())
    try:
        refused_with(add_refusal(r, "avg_pool2d", kw_int("kernel_size", 0)), "kernel_size must be an integer >= 1",
                     "avg_pool2d(0)")
        refused_with(add_refusal(r, "avg_pool2d", kw_text("kernel_size", "2")), "kernel_size must be an integer >= 1",
                     "avg_pool2d('2')")
        var st = kw_int("kernel_size", 2)
        st.put_int("stride", 0)
        refused_with(add_refusal(r, "avg_pool2d", st), "stride must be an integer >= 1", "avg_pool2d(2, stride=0)")
        # add('nope') (old: ValueError "kind must name a supported Sequential layer") is a PRODUCT GAP of the C form:
        # autograd/sequential_admit.mojo:1481-1484 answers every name without a bare code with the NotImplementedError
        # of a layer taking arguments (checks-c-RESULT.md); no check pins either text here
        refused_with(add_refusal(r, "dropout", kw_float("p", 1.5)), "p must be in [0, 1)", "dropout(1.5)")
    finally:
        pb_free(r)
    var y = List[Float32](length=8, fill=Float32(0))
    var nl = seq_new(List[Int]())
    try:
        # (lane w716a: configured before its layer: configure refuses a model whose layers hold no parameter too,
        # identity.sequential-refusals.no-parameters)
        compile_ok(nl, "mse", "adam", 0.001)
        add0(nl, "sigmoid")
        refused_with(fit_y_refusal(nl, List[Float32](length=24, fill=Float32(0)), 8, 3, 1, y, 1),
                     "add at least one Linear layer", "no Linear layer")
    finally:
        pb_free(nl)
    var big = seq_new(ints3(1, 4, 4))
    try:
        add_ok(big, "avg_pool2d", kw_int("kernel_size", 8))
        add0(big, "flatten")
        add_ok(big, "linear", kw_int("out_features",1))
        compile_ok(big, "mse", "adam", 0.001)
        refused_with(fit_y_refusal(big, List[Float32](length=64, fill=Float32(0)), 4, 16, 1,
                                   List[Float32](length=4, fill=Float32(0)), 1),
                     "kernel is larger than the", "avg_pool2d(8) on 4 x 4")
    finally:
        pb_free(big)
    var pm = seq_new(ints3(2, 2, 3))
    try:
        add_ok(pm, "permute", kw_ints("axes", ints3(0, 0, 1)))
        add0(pm, "flatten")
        add_ok(pm, "linear", kw_int("out_features",1))
        compile_ok(pm, "mse", "adam", 0.001)
        refused_with(fit_y_refusal(pm, List[Float32](length=96, fill=Float32(0)), 8, 12, 1, y, 1),
                     "must list each of the 3 sample axes once", "permute((0, 0, 1))")
    finally:
        pb_free(pm)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_activation_describe()
        elif which == 1:
            check_activation_defaults()
        elif which == 2:
            check_activation_refusals()
        elif which == 3:
            check_prelu_fit()
        elif which == 4:
            check_extra_names_describe()
        elif which == 5:
            check_extra_defaults()
        elif which == 6:
            check_extra_refusals()
        elif which == 7:
            check_glu_halves()
        elif which == 8:
            check_extra_round_trip()
        elif which == 9:
            check_conv_describe()
        elif which == 10:
            check_conv_refusals_add()
        elif which == 11:
            check_conv_refusals_fit()
        elif which == 12:
            check_conv_round_trip()
        elif which == 13:
            check_norms()
        elif which == 14:
            check_log_softmax()
        else:
            check_coverage()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = [
        "activation_describe", "activation_defaults", "activation_refusals", "prelu_fit", "extra_names_describe",
        "extra_defaults", "extra_refusals", "glu_halves", "extra_round_trip", "conv_describe", "conv_refusals_add",
        "conv_refusals_fit", "conv_round_trip", "norms", "log_softmax", "coverage",
    ]
    for k in range(len(names)):  # small-loop(16 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c layers"))
