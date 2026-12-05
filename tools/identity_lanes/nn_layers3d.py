# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nn-layers-3d's IDENTITY LANES (2026-11-29): the 3-D decoder layers (autograd/nn_layers3d.mojo codes 79, 80)
# and the Sequential layer objects (bindings/mojolearn/_x_sequence_layers.py), one seeded training step each through
# the tape (tools/identity_lanes/sequence.py `_composed`: 16 seeded rows, mse, sgd, one full unshuffled batch), and
# the 3-D UNet under dice_ce; loss, parameters and predictions digested. Loaded by tools/identity_break.py
# `_load_lane_fragments` like tools/identity_lanes/nn_conv3d.py.
#
# LIGHT (AGENTS.md "Verification has light fixtures"): each path once, at the smallest size that reaches it.
#   sequence-composed-conv-transpose3d  conv_transpose3d grouped with stride 2 and output_padding (the layer
#                                       object), then the method form with an anisotropic kernel and padding
#   sequence-composed-upsample3d        Upsample on a volume chosen by rank (nearest x2), then trilinear to a size
#                                       triple with align_corners, then the method form upsample3d without
#   sequence-composed-layer-objects     Conv3d and ConvTranspose2d objects (the existing layers' codes) and
#                                       batch_norm3d / instance_norm3d
#   sequence-composed-unet3d            UNet((2, 4, 4) volumes, depth 1, two classes), transposed and trilinear


@lane("sequence-composed-conv-transpose3d")
def _(ml, X, yc, yr, Xh=None):
    """Over (2, 2, 2, 2) volumes: ConvTranspose3d(2, 4, 2, stride=2, output_padding=1, groups=2), relu,
    conv_transpose3d(2, (1, 3, 3), padding=(0, 1, 1)), flatten, linear(1)."""
    return _composed(ml, (2, 2, 2, 2), lambda m: m.add(ml.ConvTranspose3d(2, 4, 2, stride=2, output_padding=1,
                                                                          groups=2)).relu()
                     .conv_transpose3d(2, (1, 3, 3), padding=(0, 1, 1)).flatten().linear(1), 90)


@lane("sequence-composed-upsample3d")
def _(ml, X, yc, yr, Xh=None):
    """Over (1, 2, 2, 2) volumes: Upsample(scale_factor=2) (nearest, the 3-D kind chosen by the input's rank),
    conv3d(2, 3, padding=1), Upsample(size=(5, 6, 7), mode='trilinear', align_corners=True), the method form
    upsample3d(size=(6, 7, 8), mode='trilinear') (align_corners off; lane fault-links-1, 2026-11-29: no lane called
    Sequential.upsample3d), flatten, linear(1)."""
    return _composed(ml, (1, 2, 2, 2), lambda m: m.add(ml.Upsample(scale_factor=2)).conv3d(2, 3, padding=1)
                     .add(ml.Upsample(size=(5, 6, 7), mode="trilinear", align_corners=True))
                     .upsample3d(size=(6, 7, 8), mode="trilinear").flatten().linear(1), 91)


@lane("sequence-composed-layer-objects")
def _(ml, X, yc, yr, Xh=None):
    """Over (1, 4, 4, 4) volumes: Conv3d(1, 2, 3, padding=1), batch_norm3d(2), relu, instance_norm3d(2,
    affine=True), reshape to (2, 16, 4), ConvTranspose2d(2, 1, 2, stride=2), flatten, linear(1)."""
    return _composed(ml, (1, 4, 4, 4), lambda m: m.add(ml.Conv3d(1, 2, 3, padding=1)).batch_norm3d(2).relu()
                     .instance_norm3d(2, affine=True).reshape((2, 16, 4)).add(ml.ConvTranspose2d(2, 1, 2, stride=2))
                     .flatten().linear(1), 92)


_NN_L3_ROWS = 4
_NN_L3_VOXELS = 32  # 2 x 4 x 4


def _nn_l3_unet_parts(B, m, x, y, prefix, parts):
    m = m.fit(x, y, epochs=1, batch_size=_NN_L3_ROWS, shuffle=False, seed=7)
    d = lambda a: _sequence_tape_digest(B, a)
    parts[prefix + "loss"] = d(np.asarray(m.loss_curve_, dtype=np.float32))
    parts[prefix + "params"] = d(m.params_)
    parts[prefix + "pred"] = d(m.predict(x))


@lane("sequence-composed-unet3d")
def _(ml, X, yc, yr, Xh=None):
    """One seeded full-batch step of two UNet(1, 2, (2, 4, 4), depth=1, base_channels=2) models under dice_ce:
    transposed upsampling with batch norm, and trilinear upsampling with group norm (2 groups). Inputs and masks
    are seeded in Mojo."""
    B = _sequence_tape_binding(ml)
    x = _sequence_tape_seeded(B, (_NN_L3_ROWS, _NN_L3_VOXELS), 101, 0)
    z = _sequence_tape_seeded(B, (_NN_L3_ROWS, 2, _NN_L3_VOXELS), 103, 0)
    # cpu-route: verification targets cut from the seeded arrays before the run
    y = np.ascontiguousarray((np.argmax(z, axis=1)[:, None, :] == np.arange(2)[None, :, None])
                             .astype(np.float32).reshape(_NN_L3_ROWS, 2 * _NN_L3_VOXELS))
    parts = {}
    U = lambda **kw: ml.UNet(1, 2, (2, 4, 4), depth=1, base_channels=2, numeric_mode="identical", **kw)
    _nn_l3_unet_parts(B, U().compile(loss="dice_ce", optimizer="sgd", lr=0.05), x, y, "unet3d_transposed_", parts)
    _nn_l3_unet_parts(B, U(upsampling="trilinear", norm="group", num_groups=2).compile(
        loss="dice_ce", optimizer="sgd", lr=0.05), x, y, "unet3d_trilinear_", parts)
    return _fit(parts)


_NN_LAYERS3D_LANES = ("sequence-composed-conv-transpose3d", "sequence-composed-upsample3d",
                      "sequence-composed-layer-objects")
_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", *_NN_LAYERS3D_LANES)
_batch_decl("n/a:training-step (one seeded training step of a model per decoder; its forward outputs are train "
            "parts, digested whole)", "sequence-composed-unet3d")
