# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nn-3d-infer's IDENTITY LANES (2026-11-29): Sequential.batch_norm3d, instance_norm3d and flip, ops.Session.flip,
# and Sequential.sliding_window_inference. Loaded by tools/identity_break.py `_load_lane_fragments`; the tape helpers
# (_composed, _sequence_tape_binding, _sequence_tape_seeded, _sequence_tape_digest) are
# tools/identity_lanes/sequence.py's and the Session helpers (_hw, _h) tools/identity_break.py's, called at run time.
#
# LIGHT (AGENTS.md "Verification has light fixtures"): each path once, at the smallest size that reaches it.
#   sequence-composed-3d-flip  one seeded step of a 3-D model over (2, 3, 4, 4) volumes: conv3d, batch_norm3d,
#                              flip of two sample axes (the backward too), instance_norm3d with running statistics
#   ops-flip                   Session.flip of a strided (permuted) view along two axes, its gradient
#   sequence-sliding-window    a one-level 2-D UNet and a two-layer 3-D convolution model, one seeded step each, then
#                              the windows: several colour classes and volumes in one batch, Gaussian and constant
#                              maps, a caller's map, reflect / replicate / constant padding, mirror augmentation
#                              over two axes and over one
# Fault arms: coverage-autograd-nn3d_* (tools/identity_lanes/coverage_sabotage.tsv, autograd/nn_3d_infer_sabotage.mojo).


@lane("sequence-composed-3d-flip")
def _(ml, X, yc, yr, Xh=None):
    """One seeded step of conv3d(4, 3, padding 1), batch_norm3d(4), relu, flip(dims (2, -1)), conv3d(2, (1, 2, 2)),
    instance_norm3d(2, affine, track_running_stats), adaptive_avg_pool3d(1), flatten, linear(1) over (2, 3, 4, 4)
    volumes (tools/identity_lanes/sequence.py `_composed`: loss, parameters with the running statistics,
    predictions on the training and held-out rows)."""
    return _composed(ml, (2, 3, 4, 4), lambda m: m.conv3d(4, 3, padding=1).batch_norm3d(4).relu().flip((2, -1))
                     .conv3d(2, (1, 2, 2)).instance_norm3d(2, affine=True, track_running_stats=True)
                     .adaptive_avg_pool3d(1).flatten().linear(1), 11)


@lane("ops-flip")
def _(ml, X, yc, yr, Xh=None):
    """ops.Session.flip: x (3, 4, 5) from the hashed stream, read through a permuted view (2, 0, 1) and flipped
    along axes 0 and -1, then flipped along axis 1 alone; the outputs and the gradient of x through the sum of both
    with fixed weights."""
    x0 = _hw((3, 4, 5), "nn3d-flip:x", -2.0, 2.0)
    parts = {}
    with ml.ops.Session(record=True, numeric_mode="identical") as s:
        x = s.tensor(x0, requires_grad=True)
        a = s.flip(s.permute(x, (2, 0, 1)), (0, -1))
        b = s.flip(x, 1)
        parts["flip"] = _h(np.asarray(s.numpy(a)), np.asarray(s.numpy(b)))
        loss = None
        for k, o in enumerate((a, b)):  # driver-loop: over the lane's two outputs
            c = _hw(tuple(s.shape(o)), f"nn3d-flip:c{k}", -1.0, 1.0)
            t = s.sum(s.mul(o, s.tensor(c)))
            loss = t if loss is None else s.add(loss, t)
        s.backward(loss)
        parts["grad"] = _h(np.asarray(s.grad(x)))
    return _fit(parts)


def _nn3d_masks(B, rows, classes, pixels, seed):
    """(rows, classes * pixels) one-hot masks cut from values seeded in Mojo."""
    z = _sequence_tape_seeded(B, (rows, classes, pixels), seed, 0)
    # cpu-route: verification targets cut from the seeded arrays before the run
    m = (np.argmax(z, axis=1)[:, None, :] == np.arange(classes)[None, :, None]).astype(np.float32)
    return np.ascontiguousarray(m.reshape(rows, classes * pixels))


def _nn3d_volume(B, shape, seed):
    """A C-contiguous float32 volume batch of `shape`, its values seeded in Mojo."""
    flat = _sequence_tape_seeded(B, (shape[0], int(np.prod(shape[1:]))), seed, 0)
    return np.ascontiguousarray(flat.reshape(shape))


@lane("sequence-sliding-window")
def _(ml, X, yc, yr, Xh=None):
    """Sequential.sliding_window_inference. A UNet(1, 2, 4, depth 1, base_channels 2) and a 3-D model (conv3d(2, 3,
    padding 1), relu, conv3d(2, 1)) over 4-voxel windows, each one seeded dice_ce step on 4 rows, then: 2-D two
    (1, 7, 5) volumes, overlap 0.5, Gaussian, mirror axes (0, 1), sw_batch_size 3 (six colour classes, both
    volumes in each batch); 2-D one (1, 3, 6) volume, constant map, reflect padding along the short axis;
    2-D a caller's (4, 4) map and constant padding with cval 0.5 on a (1, 3, 3) volume; 3-D one (1, 6, 3, 5)
    volume, Gaussian, replicate padding, mirror axis 2."""
    B = _sequence_tape_binding(ml)
    parts = {}
    d = lambda a: _sequence_tape_digest(B, a)
    u = ml.UNet(1, 2, 4, depth=1, base_channels=2, numeric_mode="identical")
    u = u.compile(loss="dice_ce", optimizer="sgd", lr=0.05)
    u = u.fit(_sequence_tape_seeded(B, (4, 16), 91, 0), _nn3d_masks(B, 4, 2, 16, 93), epochs=1, batch_size=4,
              shuffle=False, seed=7)
    v2 = _nn3d_volume(B, (2, 1, 7, 5), 95)
    parts["sw2d_gauss_mirror"] = d(u.sliding_window_inference(v2, sw_batch_size=3, overlap=0.5, mode="gaussian",
                                                              mirror_axes=(0, 1)))
    parts["sw2d_reflect"] = d(u.sliding_window_inference(_nn3d_volume(B, (1, 1, 3, 6), 97),
                                                         padding_mode="reflect"))
    wmap = _hw((4, 4), "nn3d-sw:map", 0.25, 1.0)
    parts["sw2d_map_cval"] = d(u.sliding_window_inference(_nn3d_volume(B, (1, 1, 3, 3), 99), roi_weight_map=wmap,
                                                          cval=0.5))
    m3 = (ml.Sequential(numeric_mode="identical", input_shape=(1, 4, 4, 4))
          .conv3d(2, 3, padding=1).relu().conv3d(2, 1)
          .compile(loss="dice_ce", optimizer="sgd", lr=0.05))
    m3 = m3.fit(_sequence_tape_seeded(B, (4, 64), 101, 0), _nn3d_masks(B, 4, 2, 64, 103), epochs=1, batch_size=4,
                shuffle=False, seed=7)
    parts["sw3d_gauss_replicate"] = d(m3.sliding_window_inference(_nn3d_volume(B, (1, 1, 6, 3, 5), 105),
                                                                  overlap=0.5, mode="gaussian",
                                                                  padding_mode="replicate", mirror_axes=2))
    return _fit(parts)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-3d-flip")
_batch_decl("n/a:inference (seeded training steps, then sliding-window inference over fixed volumes; every "
            "window batch is part of the digested output)", "sequence-sliding-window")
_batch_decl("n/a:training-step (one seeded forward and backward through the ops session; the outputs are parts, "
            "digested whole)", "ops-flip")
