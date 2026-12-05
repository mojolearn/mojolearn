# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Layer objects of Sequential (lane nn-layers-3d, 2026-11-29): Conv3d, ConvTranspose2d, ConvTranspose3d and Upsample
# with PyTorch's constructor arguments (and, lane fft-3, AFNO2D with FourCastNet's), added to a model with `Sequential.add(layer)`. Each constructor is one
# binding call: the Sequential door's "layer_spec" operation (bindings/sequential_native_pack.mojo) admits every
# argument through Sequential.add's own body and records the layer on the object; `add` reads that record
# (bindings/sequential_description_pack.mojo _add_layer_object), checks in_channels against the layer's input and
# appends the same layer the method form appends. Nothing here computes, loops or validates.
from ._x_sequence_model import _SEQUENTIAL_ENTRY, _SEQUENTIAL_CONTEXT

__all__ = ["Conv3d", "ConvTranspose2d", "ConvTranspose3d", "Upsample", "AFNO2D"]


class Conv3d:
    """A 3-D convolution layer for :class:`Sequential`, as PyTorch's
    ``nn.Conv3d``, over ``(channels, depth, height, width)`` samples.

    Add it with ``model.add(Conv3d(...))``; it is the layer
    :meth:`Sequential.conv3d` appends. ``in_channels`` is checked against
    the layer's input when it is added, so the model needs an
    ``input_shape``.

    Parameters
    ----------
    in_channels : int
        Channels of the input.
    out_channels : int
        Channels of the output.
    kernel_size : int or tuple of 3 ints
        The window along depth, height and width.
    stride : int or tuple of 3 ints, default 1
        The step between windows.
    padding : int, tuple of 3 ints, 'valid' or 'same', default 0
        Zeros added at both ends of each axis. ``'same'`` (stride 1) keeps
        the spatial size, padding ``dilation * (kernel_size - 1) // 2`` on
        each side; an odd total, which PyTorch pads unevenly, is refused.
    dilation : int or tuple of 3 ints, default 1
        The spacing between kernel taps.
    groups : int, default 1
        Channel groups; divides ``in_channels`` and ``out_channels``.
    bias : bool, default True
        Add a learned bias per output channel.
    padding_mode : {'zeros'}, default 'zeros'
        The padding's values; PyTorch's 'reflect', 'replicate' and
        'circular' are refused.

    Examples
    --------
    >>> import mojolearn
    >>> model = mojolearn.Sequential(input_shape=(1, 4, 4, 4))
    >>> model = model.add(mojolearn.Conv3d(1, 4, 3, padding=1)).add("relu").add("flatten").add("linear", 1)
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 bias=True, padding_mode="zeros"):
        _SEQUENTIAL_ENTRY(self, "layer_spec", ("Conv3d", "conv3d", in_channels, (out_channels, kernel_size, stride, padding, dilation, groups, bias), padding_mode, None), _SEQUENTIAL_CONTEXT)


class ConvTranspose2d:
    """A transposed 2-D convolution layer for :class:`Sequential`, as
    PyTorch's ``nn.ConvTranspose2d``, over ``(channels, height, width)``
    samples: the learned upsampling of a decoder.

    Add it with ``model.add(ConvTranspose2d(...))``; it is the layer
    :meth:`Sequential.conv_transpose2d` appends. ``in_channels`` is checked
    against the layer's input when it is added, so the model needs an
    ``input_shape``.

    Parameters
    ----------
    in_channels : int
        Channels of the input.
    out_channels : int
        Channels of the output.
    kernel_size : int
        The square window.
    stride : int, default 1
        The step between the input positions in the output.
    padding : int, default 0
        Positions removed at both ends of each output axis.
    output_padding : int, default 0
        Positions added at the end of each output axis, smaller than the
        stride.
    groups : int, default 1
        Channel groups; divides ``in_channels`` and ``out_channels``.
    bias : bool, default True
        Add a learned bias per output channel.
    dilation : int, default 1
        The spacing between kernel taps.
    padding_mode : {'zeros'}, default 'zeros'
        The padding's values.

    Examples
    --------
    >>> import mojolearn
    >>> model = mojolearn.Sequential(input_shape=(2, 4, 4))
    >>> model = model.add(mojolearn.ConvTranspose2d(2, 1, 2, stride=2)).add("flatten").add("linear", 1)
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1,
                 bias=True, dilation=1, padding_mode="zeros"):
        _SEQUENTIAL_ENTRY(self, "layer_spec", ("ConvTranspose2d", "conv_transpose2d", in_channels, (out_channels, kernel_size, stride, padding, output_padding, groups, bias, dilation), padding_mode, None), _SEQUENTIAL_CONTEXT)


class ConvTranspose3d:
    """A transposed 3-D convolution layer for :class:`Sequential`, as
    PyTorch's ``nn.ConvTranspose3d``, over ``(channels, depth, height,
    width)`` samples: the learned upsampling of a 3-D decoder.

    Add it with ``model.add(ConvTranspose3d(...))``; it is the layer
    :meth:`Sequential.conv_transpose3d` appends. ``in_channels`` is checked
    against the layer's input when it is added, so the model needs an
    ``input_shape``.

    Parameters
    ----------
    in_channels : int
        Channels of the input.
    out_channels : int
        Channels of the output.
    kernel_size : int or tuple of 3 ints
        The window along depth, height and width.
    stride : int or tuple of 3 ints, default 1
        The step between the input positions in the output.
    padding : int or tuple of 3 ints, default 0
        Positions removed at both ends of each output axis.
    output_padding : int or tuple of 3 ints, default 0
        Positions added at the end of each output axis, smaller than the
        stride (at most 127).
    groups : int, default 1
        Channel groups; divides ``in_channels`` and ``out_channels``.
    bias : bool, default True
        Add a learned bias per output channel.
    dilation : int or tuple of 3 ints, default 1
        The spacing between kernel taps (at most 127).
    padding_mode : {'zeros'}, default 'zeros'
        The padding's values.

    Examples
    --------
    >>> import mojolearn
    >>> model = mojolearn.Sequential(input_shape=(2, 2, 2, 2))
    >>> model = model.add(mojolearn.ConvTranspose3d(2, 1, 2, stride=2)).add("flatten").add("linear", 1)
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1,
                 bias=True, dilation=1, padding_mode="zeros"):
        _SEQUENTIAL_ENTRY(self, "layer_spec", ("ConvTranspose3d", "conv_transpose3d", in_channels, (out_channels, kernel_size, stride, padding, output_padding, groups, bias, dilation), padding_mode, None), _SEQUENTIAL_CONTEXT)


class Upsample:
    """An upsampling layer for :class:`Sequential`, as PyTorch's
    ``nn.Upsample``, over ``(channels, length)``, ``(channels, height,
    width)`` or ``(channels, depth, height, width)`` samples.

    Add it with ``model.add(Upsample(...))``. With ``mode='trilinear'`` or a
    ``size`` of three values it is the layer :meth:`Sequential.upsample3d`
    appends; otherwise the layer :meth:`Sequential.upsample` appends, or,
    in a model with an ``input_shape`` whose layer input is a volume,
    :meth:`Sequential.upsample3d`'s.

    Parameters
    ----------
    size : int, tuple of ints or None, default None
        The output size of each spatial axis.
    scale_factor : float or None, default None
        The factor of every spatial axis; give either ``size`` or
        ``scale_factor``.
    mode : {'nearest', 'linear', 'bilinear', 'trilinear'}, default 'nearest'
        The interpolation; the linear modes match the sample's rank.
    align_corners : bool or None, default None
        With a linear mode: align the corner positions of input and output.
    recompute_scale_factor : None or False, default None
        The scale of each axis is ``1 / scale_factor`` when one is given.

    Examples
    --------
    >>> import mojolearn
    >>> model = mojolearn.Sequential(input_shape=(1, 2, 2, 2))
    >>> model = model.add(mojolearn.Upsample(scale_factor=2, mode="trilinear")).add("flatten").add("linear", 1)
    """

    def __init__(self, size=None, scale_factor=None, mode="nearest", align_corners=None,
                 recompute_scale_factor=None):
        _SEQUENTIAL_ENTRY(self, "layer_spec", ("Upsample", "upsample", None, (size, scale_factor, mode, align_corners), "zeros", recompute_scale_factor), _SEQUENTIAL_CONTEXT)


class AFNO2D:
    """FourCastNet's adaptive Fourier neural operator block for
    :class:`Sequential`, over ``(height, width, hidden_size)`` samples
    (FourCastNet's channels-last layout).

    Add it with ``model.add(AFNO2D(...))``; it is the layer
    :meth:`Sequential.afno2d` appends: a 2-D real FFT over height and width
    (``norm='ortho'``), a block-diagonal complex two-layer MLP with ReLU on
    the kept modes, soft shrinkage, the inverse FFT, and the input added
    back. ``hidden_size`` is checked against the input's last axis when the
    model is built. The parameters ``w1``, ``b1``, ``w2`` and ``b2`` have
    FourCastNet's shapes; they are drawn uniformly with FourCastNet's
    standard deviation 0.02 (FourCastNet draws from a normal distribution).

    Parameters
    ----------
    hidden_size : int
        Channels of the input (its last axis).
    num_blocks : int, default 8
        Diagonal blocks of the MLP; divides ``hidden_size``.
    sparsity_threshold : float, default 0.01
        The soft shrinkage threshold.
    hard_thresholding_fraction : float, default 1
        The fraction of frequency modes kept, between 0 and 1.
    hidden_size_factor : int, default 1
        Width of the MLP's hidden layer per block, as a multiple of the
        block size.

    Examples
    --------
    >>> import mojolearn
    >>> model = mojolearn.Sequential(input_shape=(8, 8, 16))
    >>> model = model.add(mojolearn.AFNO2D(16, num_blocks=4)).add("flatten").add("linear", 1)
    """

    def __init__(self, hidden_size, num_blocks=8, sparsity_threshold=0.01, hard_thresholding_fraction=1,
                 hidden_size_factor=1):
        _SEQUENTIAL_ENTRY(self, "layer_spec", ("AFNO2D", "afno2d", None, (hidden_size, num_blocks, sparsity_threshold, hard_thresholding_fraction, hidden_size_factor), "zeros", None), _SEQUENTIAL_CONTEXT)


# Package-import connection (glue, once): the classes whose objects Sequential.add and the door's admission accept
_SEQUENTIAL_CONTEXT["layer_spec_classes"] = (Conv3d, ConvTranspose2d, ConvTranspose3d, Upsample, AFNO2D)  # AFNO2D: lane fft-3
