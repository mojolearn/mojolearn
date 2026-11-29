# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE fp16-infer-1's IDENTITY LANES (2026-11-29): Sequential.predict_autocast, fp16 autocast inference
# (autograd/model.mojo _HalfForwardTopology, the rounding op OP_AGM_ROUND_HALF of autograd/model_ops.mojo over
# core/half_round.mojo). One lane a layer group. Each model is fitted for one seeded full-batch step in float32 (the
# fit is the existing path, digested too so a fault in it is not read as an autocast fault), then predicted under
# autocast with every method its loss admits; every output is digested whole. Loaded by tools/identity_break.py
# `_load_lane_fragments` like tools/identity_lanes/nn_unet.py; the tape helpers (_sequence_tape_binding,
# _sequence_tape_seeded, _sequence_tape_digest) are tools/identity_lanes/sequence.py's, called at run time.
#
# LIGHT (AGENTS.md "Verification has light fixtures"): each path once, at the smallest size that reaches it.
#   sequence-autocast-unet    conv2d, batch / instance / group norm (group norm: the float32 list), relu,
#                             max_pool2d, conv_transpose2d, bilinear upsample, concat; predict and predict_labels
#   sequence-autocast-dense   linear, leaky_relu, residual, layer_norm (float32 list), gelu, prelu, multiply,
#                             sigmoid; a cross_entropy classifier: predict (labels) and predict_proba (softmax,
#                             float32 list)
#   sequence-autocast-conv1d  conv1d from the float32 model input (the input cast), sigmoid, avg_pool1d, flatten,
#                             linear; an mse regressor's predict
#   sequence-autocast-conv3d  conv3d, leaky_relu, avg_pool3d, max_pool3d, flatten, linear; predict
# Fault arms (tools/identity_lanes/coverage_sabotage.tsv coverage-autograd-autocast_round_toward_zero_cpu / _gpu):
# the rounding op rounds toward zero; every lane's autocast outputs move.

_NN_AUTOCAST_ROWS = 4


def _nn_autocast_digest(B, prefix, parts, m, x, y, methods):
    m = m.fit(x, y, epochs=1, batch_size=_NN_AUTOCAST_ROWS, shuffle=False, seed=7)
    d = lambda a: _sequence_tape_digest(B, a)
    parts[prefix + "params"] = d(m.params_)
    for method in methods:  # glue: the autocast methods of this model, a fixed tuple
        parts[prefix + method] = d(m.predict_autocast(x, "float16", method))


def _nn_autocast_masks(B, classes, pixels, seed):
    """(rows, classes * pixels) one-hot masks (one class: a 0/1 mask), cut from values seeded in Mojo."""
    z = _sequence_tape_seeded(B, (_NN_AUTOCAST_ROWS, classes, pixels), seed, 0)
    # cpu-route: verification targets cut from the seeded arrays before the run
    if classes == 1:
        m = (z > 0).astype(np.float32)
    else:
        m = (np.argmax(z, axis=1)[:, None, :] == np.arange(classes)[None, :, None]).astype(np.float32)
    return np.ascontiguousarray(m.reshape(_NN_AUTOCAST_ROWS, classes * pixels))


@lane("sequence-autocast-unet")
def _(ml, X, yc, yr, Xh=None):
    """Three UNet(in_channels=1, size=4, depth=1, base_channels=2) models, one seeded dice_ce step each, then
    predict_autocast (the logits and the per-pixel labels): three classes (transposed upsampling, batch norm), two
    classes (transposed, instance norm), one class (bilinear upsampling, group norm with 2 groups). Inputs and
    masks are seeded in Mojo."""
    B = _sequence_tape_binding(ml)
    x = _sequence_tape_seeded(B, (_NN_AUTOCAST_ROWS, 16), 101, 0)
    parts = {}
    U = lambda classes, **kw: ml.UNet(1, classes, 4, depth=1, base_channels=2, numeric_mode="identical", **kw)
    both = ("predict", "predict_labels")
    _nn_autocast_digest(B, "batch_", parts, U(3).compile(loss="dice_ce", optimizer="sgd", lr=0.05), x,
                        _nn_autocast_masks(B, 3, 16, 103), both)
    _nn_autocast_digest(B, "instance_", parts, U(2, norm="instance").compile(loss="dice_ce", optimizer="sgd",
                        lr=0.05), x, _nn_autocast_masks(B, 2, 16, 107), both)
    _nn_autocast_digest(B, "group_", parts, U(1, upsampling="bilinear", norm="group", num_groups=2).compile(
        loss="dice_ce", optimizer="sgd", lr=0.05), x, _nn_autocast_masks(B, 1, 16, 109), both)
    return _fit(parts)


@lane("sequence-autocast-dense")
def _(ml, X, yc, yr, Xh=None):
    """A (6,) -> 3 classifier from the public layers: linear(8), leaky_relu, linear(8), residual to the
    leaky_relu, layer_norm, gelu, prelu, multiply by the leaky_relu output, sigmoid, linear(3); one seeded
    cross_entropy step, then predict_autocast's labels and probabilities."""
    B = _sequence_tape_binding(ml)
    x = _sequence_tape_seeded(B, (_NN_AUTOCAST_ROWS, 6), 113, 0)
    z = _sequence_tape_seeded(B, (_NN_AUTOCAST_ROWS, 3), 127, 0)
    # cpu-route: verification targets cut from the seeded arrays before the run
    y = np.argmax(z, axis=1).astype(np.int64)
    m = (ml.Sequential(numeric_mode="identical", input_shape=(6,)).linear(8).leaky_relu(0.1).linear(8).residual(1)
         .layer_norm().gelu().prelu().multiply(1).sigmoid().linear(3))
    parts = {}
    _nn_autocast_digest(B, "dense_", parts, m.compile(loss="cross_entropy", optimizer="sgd", lr=0.05), x, y,
                        ("predict", "predict_proba"))
    return _fit(parts)


@lane("sequence-autocast-conv1d")
def _(ml, X, yc, yr, Xh=None):
    """A (2, 8) -> 1 regressor from the public layers: conv1d(4, 3, padding 1) on the float32 model input (the
    autocast input cast), sigmoid, avg_pool1d(2), flatten, linear(1); one seeded mse step, then
    predict_autocast."""
    B = _sequence_tape_binding(ml)
    x = _sequence_tape_seeded(B, (_NN_AUTOCAST_ROWS, 16), 131, 0)
    y = _sequence_tape_seeded(B, (_NN_AUTOCAST_ROWS, 1), 137, 0)
    m = (ml.Sequential(numeric_mode="identical", input_shape=(2, 8)).conv1d(4, 3, padding=1).sigmoid()
         .avg_pool1d(2).flatten().linear(1))
    parts = {}
    _nn_autocast_digest(B, "conv1d_", parts, m.compile(loss="mse", optimizer="sgd", lr=0.05), x, y, ("predict",))
    return _fit(parts)


@lane("sequence-autocast-conv3d")
def _(ml, X, yc, yr, Xh=None):
    """A (1, 4, 4, 4) -> 1 regressor from the public 3-D layers: conv3d(4, 3, padding 1), leaky_relu,
    avg_pool3d(2), max_pool3d(2), flatten, linear(1); one seeded mse step, then predict_autocast."""
    B = _sequence_tape_binding(ml)
    x = _sequence_tape_seeded(B, (_NN_AUTOCAST_ROWS, 64), 139, 0)
    y = _sequence_tape_seeded(B, (_NN_AUTOCAST_ROWS, 1), 149, 0)
    m = (ml.Sequential(numeric_mode="identical", input_shape=(1, 4, 4, 4)).conv3d(4, 3, padding=1).leaky_relu()
         .avg_pool3d(2).max_pool3d(2).flatten().linear(1))
    parts = {}
    _nn_autocast_digest(B, "conv3d_", parts, m.compile(loss="mse", optimizer="sgd", lr=0.05), x, y, ("predict",))
    # the 3-D U-Net (lane nn-layers-3d): conv3d, instance norm on volumes, max_pool3d, conv_transpose3d (float16
    # compute) and, in the second model, trilinear upsampling (input dtype), concat; logits and labels
    U = lambda **kw: ml.UNet(1, 2, (4, 4, 4), depth=1, base_channels=2, norm="instance", numeric_mode="identical",
                             **kw)
    both = ("predict", "predict_labels")
    _nn_autocast_digest(B, "unet3d_", parts, U().compile(loss="dice_ce", optimizer="sgd", lr=0.05), x,
                        _nn_autocast_masks(B, 2, 64, 151), both)
    _nn_autocast_digest(B, "unet3d_trilinear_", parts, U(upsampling="trilinear").compile(
        loss="dice_ce", optimizer="sgd", lr=0.05), x, _nn_autocast_masks(B, 2, 64, 157), both)
    return _fit(parts)


_NN_AUTOCAST_LANES = ("sequence-autocast-unet", "sequence-autocast-dense", "sequence-autocast-conv1d",
                      "sequence-autocast-conv3d")
_batch_decl("n/a:training-step (one seeded float32 training step of a model, then its autocast predictions on the "
            "training rows, digested whole)", *_NN_AUTOCAST_LANES)
