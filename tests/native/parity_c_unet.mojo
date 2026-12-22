# SPDX-License-Identifier: Apache-2.0
"""UNet, SEGMENTATION LOSSES AND FLOAT16 PREDICTION AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09), from old tests
with no successor check (parity-audit-E, verdict MISSING): test_sequential_unet and test_predict_float16 (216b2387dc:
bindings/mojolearn/tests/<file>.py; each check names its old test and takes its expected values and `match=` words).
The UNet is the named constructor of core/schema/nn_sequential.json; predict / predict_proba / sliding_window_inference
take dtype='float16' (or 'half') as their option word; Sequential.predict_labels is the core's form of the old
medimage helper. Driven by name through checks/native_tests/parity_c_common.mojo.

  check_unet_layers        UNet(1, 3, 8, depth=2, base_channels=4) layer names; bilinear with group / instance / no
                           norm; six refusals
  check_unet_fits          dice_ce fit falls and predicts (8, 128) logits; flat and per-sample masks train the same
                           bits; validation data under dice; dice refusals (labels, linear head, softmax head,
                           batchmean, wrong width); a linear output stays one vector per sample; a convolution output
                           refused under mse (transposed and bilinear) and at predict after a recompile; the UNet mark
                           on the final convolution; checkpoint / resume / export round trips
  check_float16            predict(dtype='float16') returns float32 half values close to float32 (and 'half' the same
                           bits, repeated calls the same bits, the float32 default unchanged); it follows a resumed
                           fit, a new fit and load_state_dict; classifier labels and probabilities rows summing to 1;
                           binary probabilities both half values; UNet logits half values, sliding_window_inference
                           float16 / half; predict_labels int32 zeros for one class channel; the refusals (dtype,
                           an rms_norm model, an unfitted model)

Light: fixtures of at most 16 rows of 8 x 8 images; serial.
"""
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_new, pb_free, pb_attr, has_words, shown, f64s
from native.parity_c_common import (
    Block, seq_new, add_ok, add0, compile_ok, configure_refusal, layers_of, names_are, state_dict, load_state,
    params_of, predict, fit_y, pc_fit, pc_fit_refusal, pc_call, pc_call_refusal, kw_int, kw_float, kw_text,
    kw_bool, put_ints, ints1, ints2, ints3, ints4, refused_with, accepted, all_finite, same64, scratch_path, drop_file,
    save_checkpoint, export_model, from_checkpoint, load_model, grid, field_values, predict_field,
)
from native.parity_b_common import ResultArray


def _images(n: Int, size: Int, seed: Int) -> List[Float32]:
    return grid(n * size * size, 7 + 2 * seed, 13, 8)


def _masks(n: Int, classes: Int, size: Int, seed: Int) -> List[Float32]:
    """(n, classes, size, size) one-hot masks (one class: 0 / 1), flat per sample."""
    var pixels = size * size
    var y = List[Float32](length=n * classes * pixels, fill=Float32(0))
    for i in range(n):  # small-loop(fixture)
        for p in range(pixels):  # small-loop(fixture)
            var v = (i * 5 + p * 3 + seed) % 7
            if classes == 1:
                y[i * pixels + p] = Float32(1) if v > 3 else Float32(0)
            else:
                y[(i * classes + v % classes) * pixels + p] = Float32(1)
    return y^


def _unet(in_c: Int, out_c: Int, size: List[Int], depth: Int, base: Int, upsampling: String, norm: String,
          groups: Int) raises -> Int:
    var kw = kw_int("in_channels", in_c)
    kw.put_int("out_channels", out_c)
    if len(size) == 1:
        kw.put_int("size", size[0])
    else:
        put_ints(kw, "size", size)
    kw.put_int("depth", depth)
    kw.put_int("base_channels", base)
    if upsampling.byte_length() > 0:
        kw.put_text("upsampling", upsampling)
    if norm == "none":
        kw.put_none("norm")
    elif norm.byte_length() > 0:
        kw.put_text("norm", norm)
    if groups > 0:
        kw.put_int("num_groups", groups)
    kw.put_text("numeric_mode", "identical")
    return pb_new(String("UNet"), kw)


def _unet_refusal(kw: Kw) raises -> String:
    var h = 0
    try:
        h = pb_new(String("UNet"), kw)
    except error:
        return String(error)
    pb_free(h)
    return String("")


def _count(names: List[String], name: String) -> Int:
    var n = 0
    for i in range(len(names)):  # small-loop(a model's layers)
        if names[i] == name:
            n += 1
    return n


def check_unet_layers() raises:
    """test_sequential_unet test_unet_layers_transposed_batch, test_unet_norm_and_bilinear and
    test_unet_refusals_in_words."""
    var m = _unet(1, 3, ints1(8), 2, 4, String(""), String(""), 0)
    try:
        var d: List[String] = ["conv2d", "batch_norm", "relu", "conv2d", "batch_norm", "relu"]
        # double + pool + double + pool + double + up + double + up + double + conv2d
        var exact = List[String]()
        for k in range(6):  # small-loop(fixture)
            exact.append(d[k])
        exact.append("max_pool2d")
        for k in range(6):  # small-loop(fixture)
            exact.append(d[k])
        exact.append("max_pool2d")
        for k in range(6):  # small-loop(fixture)
            exact.append(d[k])
        exact.append("conv_transpose2d")
        exact.append("concat")
        for k in range(6):  # small-loop(fixture)
            exact.append(d[k])
        exact.append("conv_transpose2d")
        exact.append("concat")
        for k in range(6):  # small-loop(fixture)
            exact.append(d[k])
        exact.append("conv2d")
        names_are(layers_of(m), exact, "UNet(1, 3, 8, depth=2)")
    finally:
        pb_free(m)
    var norms: List[String] = ["group", "instance", "none"]
    var layer: List[String] = ["group_norm", "instance_norm", ""]
    for c in range(3):  # small-loop(3 norms)
        var b = _unet(2, 1, ints2(4, 8), 1, 4, String("bilinear"), norms[c], 2)
        try:
            var names = layers_of(b).names.copy()
            require(_count(names, "upsample") == 1 and _count(names, "conv_transpose2d") == 0,
                    "bilinear UNet (" + norms[c] + ") upsampling layers")
            if c == 2:
                require(names[0] == "conv2d" and names[1] == "relu", "a UNet without norm starts conv2d, relu")
            else:
                require(_count(names, layer[c]) == 6, norms[c] + ": " + String(_count(names, layer[c])) + " norms")
        finally:
            pb_free(b)
    var words: List[String] = ["multiples of 2", "upsampling", "norm", "divisible by num_groups", "depth",
                               "base_channels"]
    for c in range(6):  # small-loop(6 cases)
        var kw = kw_int("in_channels", 1)
        kw.put_int("out_channels", 2)
        kw.put_int("size", 6 if c == 0 else 8)
        kw.put_int("depth", 0 if c == 4 else 2)
        kw.put_int("base_channels", 0 if c == 5 else 4)
        if c == 1:
            kw.put_text("upsampling", "nearest")
        elif c == 2:
            kw.put_text("norm", "layer")
        elif c == 3:
            kw.put_text("norm", "group")
            kw.put_int("num_groups", 3)
        refused_with(_unet_refusal(kw), words[c], "UNet refusal " + String(c))


def _fit_seg(m: Int, x: List[Float32], n: Int, d: Int, y: List[Float32], y_cols: Int, epochs: Int, batch: Int,
             seed: Int) raises:
    var kw = kw_int("epochs", epochs)
    kw.put_int("batch_size", batch)
    kw.put_int("seed", seed)
    kw.put_bool("shuffle", False)
    var block = Block()
    pc_fit(m, x, n, d, 1, y, y_cols, List[Int32](), kw, block)


def _conv_head(classes: Int) raises -> Int:
    var m = seq_new(ints3(1, 4, 4))
    var k = kw_int("out_channels", classes)
    k.put_int("kernel_size", 1)
    add_ok(m, "conv2d", k)
    return m


def check_unet_fits() raises:
    """test_sequential_unet test_unet_trains_under_dice_ce_and_predicts_logits,
    test_masks_flat_or_per_sample_give_the_same_words (the flat form: a C caller's masks are one row per sample),
    test_dice_refusals_in_words, test_a_linear_layer_output_is_still_one_vector_per_sample,
    test_a_convolution_output_under_another_loss_is_refused_as_before,
    test_a_convolution_output_is_refused_at_fit_and_predict_unless_segmentation and
    test_unet_checkpoint_and_export_round_trip."""
    var x8 = _images(8, 8, 4)
    var y8 = _masks(8, 2, 8, 5)
    var m = _unet(1, 2, ints1(8), 2, 4, String(""), String(""), 0)
    try:
        compile_ok(m, "dice_ce", "adam", 1e-2)
        var kw = kw_int("epochs", 4)
        kw.put_int("batch_size", 4)
        kw.put_int("seed", 6)
        var block = Block()
        pc_fit(m, x8, 8, 64, 1, y8, 128, List[Int32](), kw, block)
        var curve = pb_attr(m, String("loss_curve_"))
        require(len(curve) == 4 and all_finite(curve) and curve[3] < curve[0], "dice_ce's curve " + shown(curve))
        var out = predict(m, x8, 8, 64, 1)
        require(len(out) == 8 * 128 and all_finite(out), "UNet logits are not (8, 128) finite")
    finally:
        pb_free(m)
    var x4 = _images(4, 4, 7)
    var y4 = _masks(4, 2, 4, 8)
    var v = _unet(1, 2, ints1(4), 1, 2, String(""), String(""), 0)
    try:
        compile_ok(v, "dice", "sgd", 0.1)
        var kw = kw_int("epochs", 1)
        kw.put_int("batch_size", 4)
        kw.put_bool("shuffle", False)
        kw.put_int("seed", 9)
        var block = Block()
        block.absent()
        block.absent()
        block.absent()
        block.absent()
        block.f32(x4, ints2(4, 16))
        block.f32(y4, ints2(4, 32))
        pc_fit(v, x4, 4, 16, 1, y4, 32, List[Int32](), kw, block)
        var vc = pb_attr(v, String("validation_loss_curve_"))
        require(len(vc) >= 1 and all_finite(vc), "dice validation loss not finite")
    finally:
        pb_free(v)
    # dice refusals
    var words: List[String] = ["1 outputs but the model has 32", "end the model on a convolution",
                               "end the model on a convolution", "'mean' or 'sum'", "outputs"]
    for c in range(5):  # small-loop(5 cases)
        var h = 0
        if c == 1 or c == 2:
            h = seq_new(ints3(1, 4, 4))
            add0(h, "flatten")
            add_ok(h, "linear", kw_int("out_features", 32))
            if c == 2:
                add0(h, "softmax")
        else:
            h = _conv_head(2)
        try:
            # lane w655 (task O): configure's object form (the loss's reduction is the loss object's; Adam the
            # optimizer the old compile(loss=...) defaulted to)
            var lk = Kw()
            if c == 3:
                lk.put_text("reduction", "batchmean")
            var said = configure_refusal(h, String("dice"), lk, String("adam"), kw_float("lr", 0.001), Kw())
            if said.byte_length() == 0:
                var block = Block()
                if c == 0:
                    var labels = List[Int32](length=4, fill=Int32(0))
                    for i in range(4):  # small-loop(fixture)
                        labels[i] = Int32(i % 2)
                    said = pc_fit_refusal(h, x4, 4, 16, 1, List[Float32](), 0, labels, kw_int("epochs", 1), block)
                elif c == 4:
                    said = pc_fit_refusal(h, x4, 4, 16, 1, _masks(4, 3, 4, 11), 48, List[Int32](), kw_int("epochs", 1),
                                          block)
                else:
                    said = pc_fit_refusal(h, x4, 4, 16, 1, y4, 32, List[Int32](), kw_int("epochs", 1), block)
            refused_with(said, words[c], "dice refusal " + String(c))
        finally:
            pb_free(h)
    var lin = seq_new(ints2(3, 5))
    try:
        add_ok(lin, "linear", kw_int("out_features",4))
        compile_ok(lin, "mse", "adam", 0.001)
        var block = Block()
        refused_with(pc_fit_refusal(lin, List[Float32](length=30, fill=Float32(0)), 2, 15, 1,
                                    List[Float32](length=24, fill=Float32(0)), 12, List[Int32](), kw_int("epochs", 1),
                                    block), "one vector per sample", "a linear output of (3, 4)")
    finally:
        pb_free(lin)
    var ups: List[String] = ["transposed", "bilinear"]
    var uwords: List[String] = ["one vector per sample", "add at least one Linear"]
    for c in range(2):  # small-loop(2 upsamplings)
        var u = _unet(1, 2, ints1(4), 1, 2, ups[c], String(""), 0)
        try:
            compile_ok(u, "mse", "adam", 0.001)
            var block = Block()
            refused_with(pc_fit_refusal(u, x4, 4, 16, 1, y4, 32, List[Int32](), kw_int("epochs", 1), block), uwords[c],
                         "a UNet under mse (" + ups[c] + ")")
        finally:
            pb_free(u)
    var plain = _conv_head(2)
    try:
        compile_ok(plain, "mse", "adam", 0.001)
        var block = Block()
        refused_with(pc_fit_refusal(plain, x4, 4, 16, 1, y4, 32, List[Int32](), kw_int("epochs", 1), block),
                     "add at least one Linear layer", "a convolution head under mse")
        compile_ok(plain, "dice", "adam", 0.001)
        _fit_seg(plain, x4, 4, 16, y4, 32, 1, 4, 17)
        require(len(predict(plain, x4, 4, 16, 1)) == 4 * 32, "the dice model's predict is not (4, 32)")
        compile_ok(plain, "mse", "adam", 0.001)
        var none = Kw()
        var pb = Block()
        refused_with(pc_call_refusal(plain, String("predict"), x4, 4, 16, 1, none, pb), "add at least one Linear layer",
                     "predict after a recompile under mse")
    finally:
        pb_free(plain)
    var mark = _unet(1, 2, ints1(4), 1, 2, String(""), String(""), 0)
    try:
        var l = layers_of(mark)
        require(l.floats[l.count() - 1] == 1.0, "the UNet mark on the final convolution is " + String(l.floats[l.count() - 1]))
    finally:
        pb_free(mark)
    var u3 = _unet(1, 3, ints1(4), 1, 2, String(""), String("group"), 2)
    var ckpt = scratch_path("unet.ckpt")
    var mlx = scratch_path("unet.mlx")
    try:
        compile_ok(u3, "dice_ce", "adam", 1e-2)
        var y3 = _masks(4, 3, 4, 13)
        var x3 = _images(4, 4, 12)
        var kw = kw_int("epochs", 2)
        kw.put_int("seed", 14)
        var block = Block()
        pc_fit(u3, x3, 4, 16, 1, y3, 48, List[Int32](), kw, block)
        var want = predict(u3, x3, 4, 16, 1)
        save_checkpoint(u3, ckpt)
        var back = from_checkpoint(ckpt)
        try:
            names_are(layers_of(back), layers_of(u3).names, "the UNet checkpoint's layers")
            require(same64(predict(back, x3, 4, 16, 1), want), "the UNet checkpoint predicts other bits")
            var rk = kw_int("epochs", 1)
            rk.put_bool("resume", True)
            var b1 = Block()
            pc_fit(u3, x3, 4, 16, 1, y3, 48, List[Int32](), rk, b1)
            var b2 = Block()
            pc_fit(back, x3, 4, 16, 1, y3, 48, List[Int32](), rk, b2)
            require(same64(params_of(back), params_of(u3)), "the resumed UNet checkpoint trains other bits")
        finally:
            pb_free(back)
        export_model(u3, mlx)
        var loaded = load_model(mlx)
        try:
            require(same64(predict(loaded, x3, 4, 16, 1), predict(u3, x3, 4, 16, 1)), "the UNet export predicts others")
        finally:
            pb_free(loaded)
    finally:
        pb_free(u3)
        drop_file(ckpt)
        drop_file(mlx)


def _is_half(values: List[Float64]) -> Bool:
    for i in range(len(values)):  # small-loop(a check's outputs)
        var f = Float32(values[i])
        if Float64(Float32(Float16(f))) != Float64(f):
            return False
    return True


def _close_all(a: List[Float64], b: List[Float64], tol: Float64) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a check's outputs)
        if abs(a[i] - b[i]) > tol * (1.0 + abs(b[i])):
            return False
    return True


def _pred(h: Int, method: String, x: List[Float32], n: Int, d: Int, dtype: String) raises -> List[Float64]:
    var kw = Kw()
    if dtype.byte_length() > 0:
        kw.put_text("dtype", dtype)
    var block = Block()
    var out = pc_call(h, method, x, n, d, 1, kw, block)
    require(len(out) > 0, method + " answered no field")
    return f64s(out[0])


def _pred_refusal(h: Int, method: String, x: List[Float32], n: Int, d: Int, dtype: String) raises -> String:
    try:
        _ = _pred(h, method, x, n, d, dtype)
    except error:
        return String(error)
    return String("")


def _regressor(lr: Float64) raises -> Int:
    """test_predict_float16 `regressor()` (input_shape (2, 8): conv1d(4, 3, padding=1).leaky_relu().avg_pool1d(2)
    .flatten().linear(1), sgd)."""
    var m = seq_new(ints2(2, 8))
    var k = kw_int("out_channels", 4)
    k.put_int("kernel_size", 3)
    k.put_int("padding", 1)
    add_ok(m, "conv1d", k)
    add_ok(m, "leaky_relu", Kw())
    add_ok(m, "avg_pool1d", kw_int("kernel_size", 2))
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("out_features",1))
    compile_ok(m, "mse", "sgd", lr)
    _fit_seg(m, grid(256, 7, 13, 8), 16, 16, _line(16), 1, 1, 16, 0)
    return m


def _line(n: Int) -> List[Float32]:
    var y = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture)
        y[i] = Float32(-1.0 + 2.0 * Float64(i) / Float64(n - 1))
    return y^


def check_float16() raises:
    """test_predict_float16: every test but the params_ writeable-flag ones (a NumPy flag) and the assigned-params_
    rows (the Python attribute form)."""
    var x = grid(256, 7, 13, 8)
    var m = _regressor(0.01)
    try:
        var full = _pred(m, "predict", x, 16, 16, String(""))
        var half = _pred(m, "predict", x, 16, 16, String("float16"))
        require(len(half) == len(full) and _is_half(half), "predict(float16) is not half values")
        require(_close_all(half, full, 2e-2), "predict(float16) is not close to float32")
        require(same64(full, _pred(m, "predict", x, 16, 16, String("float32"))), "predict(float32) differs")
        require(same64(half, _pred(m, "predict", x, 16, 16, String("half"))), "'half' differs from 'float16'")
        require(same64(half, _pred(m, "predict", x, 16, 16, String("float16"))), "a repeated float16 call differs")
        refused_with(_pred_refusal(m, "predict", x, 16, 16, String("bfloat16")), "dtype must be 'float32' or 'float16'",
                     "dtype='bfloat16'")
        refused_with(_pred_refusal(m, "predict_proba", x, 16, 16, String("float64")),
                     "dtype must be 'float32' or 'float16'", "predict_proba dtype='float64'")
    finally:
        pb_free(m)
    var r = _regressor(0.2)
    try:
        var before16 = _pred(r, "predict", x, 16, 16, String("float16"))
        var before32 = _pred(r, "predict", x, 16, 16, String(""))
        var kw = kw_int("epochs", 2)
        kw.put_int("batch_size", 16)
        kw.put_bool("shuffle", False)
        kw.put_bool("resume", True)
        var block = Block()
        pc_fit(r, x, 16, 16, 1, _line(16), 1, List[Int32](), kw, block)
        var twin = _regressor(0.2)
        try:
            load_state(twin, state_dict(r))
            var resumed16 = _pred(r, "predict", x, 16, 16, String("float16"))
            var resumed32 = _pred(r, "predict", x, 16, 16, String(""))
            require(same64(resumed16, _pred(twin, "predict", x, 16, 16, String("float16"))),
                    "float16 predict does not follow a resumed fit")
            require(same64(resumed32, _pred(twin, "predict", x, 16, 16, String(""))),
                    "float32 predict does not follow a resumed fit")
            require(not same64(resumed16, before16) and not same64(resumed32, before32), "the resumed fit moved nothing")
            var fresh = _regressor(0.2)
            try:
                load_state(r, state_dict(fresh))
                require(same64(_pred(r, "predict", x, 16, 16, String("")), before32),
                        "float32 predict does not follow load_state_dict")
                require(same64(_pred(r, "predict", x, 16, 16, String("float16")), before16),
                        "float16 predict does not follow load_state_dict")
            finally:
                pb_free(fresh)
        finally:
            pb_free(twin)
    finally:
        pb_free(r)
    var xc = grid(96, 5, 11, 8)
    var c = seq_new(ints1(6))
    try:
        add_ok(c, "linear", kw_int("out_features",8))
        add0(c, "relu")
        add_ok(c, "linear", kw_int("out_features",3))
        compile_ok(c, "cross_entropy", "sgd", 0.05)
        var labels = List[Int32](length=16, fill=Int32(0))
        for i in range(16):  # small-loop(fixture)
            labels[i] = Int32(i % 3)
        var kw = kw_int("epochs", 1)
        kw.put_int("batch_size", 16)
        kw.put_bool("shuffle", False)
        var block = Block()
        pc_fit(c, xc, 16, 6, 1, List[Float32](), 0, labels, kw, block)
        var lab = _pred(c, "predict", xc, 16, 6, String("float16"))
        require(len(lab) == 16, "float16 labels are not (16,)")
        for i in range(16):  # small-loop(16 rows)
            require(lab[i] == 0.0 or lab[i] == 1.0 or lab[i] == 2.0, "a float16 label outside classes_")
        var proba = _pred(c, "predict_proba", xc, 16, 6, String("float16"))
        require(len(proba) == 48, "float16 proba is not (16, 3)")
        for i in range(16):  # small-loop(16 rows)
            var s = proba[3 * i] + proba[3 * i + 1] + proba[3 * i + 2]
            require(abs(s - 1.0) <= 1e-5, "a float16 proba row sums to " + String(s))
        require(_close_all(proba, _pred(c, "predict_proba", xc, 16, 6, String("")), 2e-2), "float16 proba far off")
    finally:
        pb_free(c)
    var bce = seq_new(ints1(6))
    try:
        add_ok(bce, "linear", kw_int("out_features",8))
        add0(bce, "relu")
        add_ok(bce, "linear", kw_int("out_features",1))
        compile_ok(bce, "bce_with_logits", "sgd", 0.05)
        var labels = List[Int32](length=16, fill=Int32(0))
        for i in range(16):  # small-loop(fixture)
            labels[i] = Int32(i % 2)
        var kw = kw_int("epochs", 1)
        kw.put_int("batch_size", 16)
        var block = Block()
        pc_fit(bce, xc, 16, 6, 1, List[Float32](), 0, labels, kw, block)
        var proba = _pred(bce, "predict_proba", xc, 16, 6, String("float16"))
        require(len(proba) == 32 and _is_half(proba), "binary float16 proba is not (16, 2) half values")
    finally:
        pb_free(bce)
    var xu = grid(64, 7, 13, 8)
    var mu = List[Float32](length=64, fill=Float32(0))
    for i in range(64):  # small-loop(fixture)
        mu[i] = Float32(1) if xu[i] > Float32(0) else Float32(0)
    var net = _unet(1, 1, ints1(4), 1, 2, String(""), String(""), 0)
    try:
        compile_ok(net, "dice_ce", "sgd", 0.05)
        _fit_seg(net, xu, 4, 16, mu, 16, 1, 4, 0)
        require(_is_half(_pred(net, "predict", xu, 4, 16, String("float16"))), "UNet float16 logits not half values")
        var vol = grid(64, 3, 13, 8)
        var outs = List[List[Float64]]()
        var dts: List[String] = ["", "float16", "half"]
        for k in range(3):  # small-loop(3 dtypes)
            var kw = kw_float("overlap", 0.5)
            kw.put_text("mode", "gaussian")
            put_ints(kw, "mirror_axes", ints2(0, 1))
            if dts[k].byte_length() > 0:
                kw.put_text("dtype", dts[k])
            var block = Block()
            block.f32(vol, ints4(1, 1, 8, 8))
            block.absent()
            var none = List[Float32]()
            var got = pc_call(net, String("sliding_window_inference"), none, 0, 0, 0, kw, block)
            outs.append(f64s(got[0]))
        require(len(outs[1]) == len(outs[0]) and _is_half(outs[1]), "the float16 window is not half values")
        require(_close_all(outs[1], outs[0], 2e-2), "the float16 window is far from float32")
        require(same64(outs[1], outs[2]), "the 'half' window differs from 'float16'")
        var lk = kw_text("dtype", "float16")
        var lb = Block()
        lb.f32(xu, ints4(4, 1, 4, 4))
        var empty = List[Float32]()
        var labels = pc_call(net, String("predict_labels"), empty, 0, 0, 0, lk, lb)
        var lv = f64s(labels[0])
        require(len(lv) == 64, "predict_labels is not (4, 4, 4)")
        for i in range(64):  # small-loop(64 pixels)
            require(lv[i] == 0.0, "one class channel labels a pixel " + String(lv[i]))
    finally:
        pb_free(net)
    var rms = seq_new(ints2(8, 4))
    try:
        add_ok(rms, "linear", kw_int("out_features",4))
        add_ok(rms, "rms_norm", Kw())
        add0(rms, "flatten")
        add_ok(rms, "linear", kw_int("out_features",1))
        compile_ok(rms, "mse", "sgd", 0.01)
        var xr = grid(256, 7, 13, 8)
        _fit_seg(rms, xr, 8, 32, List[Float32](length=8, fill=Float32(0)), 1, 1, 8, 0)
        refused_with(_pred_refusal(rms, "predict", xr, 8, 32, String("float16")), "no float16 autocast form",
                     "an rms_norm model in float16")
        require(_pred_refusal(rms, "predict", xr, 8, 32, String("")).byte_length() == 0, "float32 predict refused")
    finally:
        pb_free(rms)
    var unfit = seq_new(ints1(4))
    try:
        add_ok(unfit, "linear", kw_int("out_features",1))
        refused_with(_pred_refusal(unfit, "predict", List[Float32](length=8, fill=Float32(0)), 2, 4, String("float16")),
                     "fit", "an unfitted model in float16")
    finally:
        pb_free(unfit)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_unet_layers()
        elif which == 1:
            check_unet_fits()
        else:
            check_float16()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["unet_layers", "unet_fits", "float16"]
    for k in range(len(names)):  # small-loop(3 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c unet"))
