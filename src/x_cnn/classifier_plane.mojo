# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One convolution block's output plane of `CNNClassifier`: the one rule its layout (x_cnn/classifier_run.mojo) and its
gradient in a session (autograd/member_compose_nets.mojo) read. A module of its own, so that neither takes the other's
code along."""


@fieldwise_init
struct CnnClfBlockPlane(Copyable, Movable):
    """One conv block's output plane (`_build`): height, width, and whether
    the block keeps its MaxPool2d."""
    var h: Int
    var w: Int
    var pools: Bool


def cnnclf_run_block_plane(h: Int, w: Int, kernel: Int, pool: Int) -> CnnClfBlockPlane:
    """The 'same'-padded convolution (padding kernel // 2), then the pool when
    the plane holds one window and the pool is larger than one."""
    var ch = h + 2 * (kernel // 2) - kernel + 1
    var cw = w + 2 * (kernel // 2) - kernel + 1
    if ch >= pool and cw >= pool and pool > 1:
        return CnnClfBlockPlane(ch // pool, cw // pool, True)
    return CnnClfBlockPlane(ch, cw, False)
