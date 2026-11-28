# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nn-unet-2's IDENTITY LANE (2026-11-28): UNet (bindings/sequential_unet_unpack.mojo) trained under the
# dice and dice_ce losses (autograd/nn_seg_losses.mojo), one seeded full-batch step of three one-level U-Nets on
# 4 x 4 images, digested whole (loss curve, parameters, predictions). Loaded by tools/identity_break.py
# `_load_lane_fragments` like tools/identity_lanes/nn_losses_2.py; the tape helpers (_sequence_tape_binding,
# _sequence_tape_seeded, _sequence_tape_digest) are tools/identity_lanes/sequence.py's, called at run time.
#
# LIGHT (AGENTS.md "Verification has light fixtures"): each path once, at the smallest size that reaches it.
#   unet_dice_ce_  three classes, transposed upsampling, batch norm, dice_ce 'mean': the softmax dice and the
#                  channel cross-entropy (seg_channel_cross_entropy, C >= 2)
#   unet_bce_      one class, bilinear upsampling, group norm, dice_ce 'mean': the sigmoid dice and the binary
#                  cross-entropy of one class (C == 1)
#   unet_dice_     two classes, transposed upsampling, instance norm, dice 'sum': loss='dice' itself (the
#                  LOSS_DICE branch of autograd/model.mojo _fit_loss) under the 'sum' reduction

_NN_UNET_ROWS = 4
_NN_UNET_PIXELS = 16  # 4 x 4


def _nn_unet_masks(B, classes, seed):
    """(rows, classes * 16) one-hot masks (one class: a 0/1 mask), cut from values seeded in Mojo."""
    z = _sequence_tape_seeded(B, (_NN_UNET_ROWS, classes, _NN_UNET_PIXELS), seed, 0)
    # cpu-route: verification targets cut from the seeded arrays before the run
    if classes == 1:
        m = (z > 0).astype(np.float32)
    else:
        m = (np.argmax(z, axis=1)[:, None, :] == np.arange(classes)[None, :, None]).astype(np.float32)
    return np.ascontiguousarray(m.reshape(_NN_UNET_ROWS, classes * _NN_UNET_PIXELS))


def _nn_unet_parts(B, m, x, y, prefix, parts):
    m = m.fit(x, y, epochs=1, batch_size=_NN_UNET_ROWS, shuffle=False, seed=7)
    d = lambda a: _sequence_tape_digest(B, a)
    parts[prefix + "loss"] = d(np.asarray(m.loss_curve_, dtype=np.float32))
    parts[prefix + "params"] = d(m.params_)
    parts[prefix + "pred"] = d(m.predict(x))


@lane("sequence-composed-unet")
def _(ml, X, yc, yr, Xh=None):
    """One seeded full-batch step of three UNet(in_channels=1, size=4, depth=1, base_channels=2) models: three
    classes (transposed, batch norm) under dice_ce, one class (bilinear, group norm with 2 groups) under dice_ce,
    two classes (transposed, instance norm) under dice with reduction 'sum'. Inputs and masks are seeded in
    Mojo."""
    B = _sequence_tape_binding(ml)
    x = _sequence_tape_seeded(B, (_NN_UNET_ROWS, _NN_UNET_PIXELS), 71, 0)
    parts = {}
    U = lambda classes, **kw: ml.UNet(1, classes, 4, depth=1, base_channels=2, numeric_mode="identical", **kw)
    _nn_unet_parts(B, U(3).compile(loss="dice_ce", optimizer="sgd", lr=0.05), x, _nn_unet_masks(B, 3, 73),
                   "unet_dice_ce_", parts)
    _nn_unet_parts(B, U(1, upsampling="bilinear", norm="group", num_groups=2).compile(
        loss="dice_ce", optimizer="sgd", lr=0.05), x, _nn_unet_masks(B, 1, 79), "unet_bce_", parts)
    _nn_unet_parts(B, U(2, norm="instance").compile(loss="dice", reduction="sum", optimizer="sgd", lr=0.05), x,
                   _nn_unet_masks(B, 2, 83), "unet_dice_", parts)
    return _fit(parts)


_batch_decl("n/a:training-step (one seeded training step of a model per loss; its forward outputs are train "
            "parts, digested whole)", "sequence-composed-unet")
