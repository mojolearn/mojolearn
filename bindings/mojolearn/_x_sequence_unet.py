# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# UNet (lane nn-unet-2, 2026-11-28): the U-Net segmentation model as a Sequential of the existing public layers.
# One binding call: the Sequential door's "unet" operation (bindings/sequential_unet_unpack.mojo) admits the
# arguments, constructs the Sequential and appends every layer with Sequential.add's own body. Nothing here
# computes, loops or validates. A function, not a subclass: the Sequential door admits its exact class only, and
# the model is a plain Sequential (fit, predict, export, save and load as every Sequential).
from ._x_sequence_model import Sequential, _SEQUENTIAL_ENTRY, _SEQUENTIAL_CONTEXT

__all__ = ["UNet"]


def UNet(in_channels, out_channels, size, *, depth=4, base_channels=64, upsampling="transposed", norm="batch",
         num_groups=8, numeric_mode=None, device=None):
    """Build a U-Net segmentation model (Ronneberger, Fischer and Brox,
    2015) as a :class:`Sequential`.

    The encoder applies two 3 x 3 (3 x 3 x 3 for a volume) convolutions (each
    followed by the normalization and a ReLU) at ``depth + 1`` levels, halving
    each spatial axis with a 2 x 2 (2 x 2 x 2) max pooling between levels and
    doubling the channels
    from ``base_channels``. The decoder upsamples level by level, joins the
    encoder's output of the same level along the channels (the skip
    connection) and applies two convolutions again. A final 1 x 1
    convolution gives ``out_channels`` logits at every pixel.

    Train it with ``compile(loss="dice")`` or ``compile(loss="dice_ce")`` on
    masks of shape ``(n_samples, out_channels, height, width)``, one channel
    a class.

    Parameters
    ----------
    in_channels : int
        Channels of each input image.
    out_channels : int
        Classes (output channels) at every pixel.
    size : int, (int, int) or (int, int, int)
        Height and width of the images; both must be multiples of
        ``2 ** depth``. A ``(depth, height, width)`` triple builds the 3-D
        U-Net of volumes (3-D convolutions, poolings and upsamplings), all
        three multiples of ``2 ** depth``.
    depth : int, default 4
        Number of poolings (and of upsamplings).
    base_channels : int, default 64
        Channels of the first level; level ``l`` has ``base_channels * 2**l``.
    upsampling : {'transposed', 'bilinear', 'trilinear'}, default 'transposed'
        ``'transposed'``: a 2 x 2 (2 x 2 x 2) transposed convolution with
        stride 2 that halves the channels; ``'bilinear'`` (2-D) or
        ``'trilinear'`` (3-D): linear upsampling by 2 with
        ``align_corners=True``, keeping the channels.
    norm : {'batch', 'group', 'instance'} or None, default 'batch'
        The normalization after each 3 x 3 convolution: batch norm, group
        norm with ``num_groups`` groups, instance norm with a learned scale
        and shift, or none (the convolutions then have a bias).
    num_groups : int, default 8
        Groups of ``norm='group'``; must divide ``base_channels``.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode. None uses the library default.
    device : str or None, default None
        Device of the model, as for :class:`Sequential`.

    Returns
    -------
    Sequential
        The model, with ``input_shape=(in_channels, height, width)`` (or
        ``(in_channels, depth, height, width)``). Its predictions are the
        ``out_channels`` logits of every pixel (voxel) of each sample,
        channel by channel in row-major order.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((8, 1, 32, 32), dtype=np.float32)
    >>> masks = np.zeros((8, 2, 32, 32), np.float32)
    >>> masks[:, 1] = X[:, 0] > 0.5
    >>> masks[:, 0] = 1 - masks[:, 1]
    >>> model = mojolearn.UNet(1, 2, 32, depth=2, base_channels=8)
    >>> model = model.compile(loss="dice_ce", optimizer="adam", lr=1e-3)
    >>> model = model.fit(X, masks, epochs=2, batch_size=4, seed=0)
    >>> logits = model.predict(X).reshape(8, 2, 32, 32)
    """
    return _SEQUENTIAL_ENTRY(Sequential, "unet", (in_channels, out_channels, size, depth, base_channels, upsampling,
                                                  norm, num_groups, numeric_mode, device), _SEQUENTIAL_CONTEXT)
