# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CNN layers (Conv2d, Conv1d, the max and average pools, BatchNorm2d, BatchNorm1d, Dropout2d, the
adaptive pools, BasicBlock) over the compiled layer owner (bindings/xcnn_native_pack.mojo).

Moved whole out of `_expansion_cnn.py` (lane py-algo-b3, 2026-11-28); `_expansion_cnn` and
`mojolearn.<name>` still name these classes.
"""
from . import _device_table, _native_xcnn_bridge
from . import _digest_fields, _digest_rows_neural  # noqa: F401 - the layers' digest rows (lane covn-digest)
from ._cnn_common import _Layer, _XCNN, _XCNN_CONTEXT
from ._mode import CheckMixin as _CheckMixin

# `digest_` and `training_digest_` of the layers (lane covn-digest, 2026-12-01): the one mechanism's own property
# objects (python/mojolearn/_mode.py `CheckMixin`, as _forest_host.py takes them), one native call each
# (bindings/fitted_digest_door.mojo), on Conv2d, the pools, the batch norms, Dropout2d, the adaptive pools and
# BasicBlock (their subclasses inherit them). Not the CheckMixin base: a layer has no `check` answer method, and a
# CheckMixin instance inside a layered model would be hashed as a member estimator, not entered as a layer
# (CNNClassifier `layers_`). Hashed: the learned arrays and running statistics (the public fields), and the
# architecture words the weights' shapes do not carry (python/mojolearn/_digest_rows_neural.py); a layer without
# learned arrays is fitted from construction (bindings/xcnn_pool_native_door.mojo, xcnn_conv_native_door.mojo set
# `_mojolearn_fitted`). Not hashed: the gradients, the kept inputs, winners and masks of the last call, the device
# copies and Dropout2d's call counter (its `training_digest_`).
_DIGEST = _CheckMixin.__dict__["digest_"]
_TRAINING_DIGEST = _CheckMixin.__dict__["training_digest_"]

__all__ = ["Conv2d", "Conv1d", "MaxPool2d", "AvgPool2d", "MaxPool1d", "AvgPool1d", "BatchNorm2d", "BatchNorm1d",
           "Dropout2d", "AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "BasicBlock"]


class Conv2d(_Layer):
    """2-D convolution layer, as PyTorch's ``nn.Conv2d``.

    ``forward(x)`` takes ``(N, C, H, W)`` float32 and returns the
    convolution; ``backward(grad_out)`` returns the gradient of the input and
    sets ``grad_weight_`` and ``grad_bias_``. ``transform(X)`` is the row
    form: X is ``(n, C*H*W)`` with ``input_shape=(C, H, W)``. The weights
    are drawn at construction from ``random_state``, as PyTorch initializes
    them; ``set_weights``, ``state_dict`` and ``load_state_dict`` replace
    them.

    Parameters
    ----------
    in_channels, out_channels : int
        Channels of the input and of the output.
    kernel_size : int or (int, int)
        The window.
    stride : int or (int, int), default 1
    padding : int, (int, int), 'same' or 'valid', default 0
        'same' (stride 1) keeps the spatial size.
    dilation : int or (int, int), default 1
    groups : int, default 1
        Independent channel groups; ``groups == in_channels`` is a depthwise
        convolution.
    bias : bool, default True
    padding_mode : {'zeros', 'reflect', 'replicate', 'circular'}, default 'zeros'
    random_state : int, default 0
        Seed of the initial weights.
    input_shape : tuple or None, default None
        ``(C, H, W)`` of the rows ``transform`` takes.
    numeric_mode : {'identical', 'fast'} or None, default None
        None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        None runs on this installation's device.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> conv = mojolearn.Conv2d(3, 8, 3, padding=1)
    >>> x = np.random.default_rng(0).random((2, 3, 16, 16), dtype=np.float32)
    >>> y = conv.forward(x)
    >>> grad_x = conv.backward(np.ones((2, 8, 16, 16), np.float32))
    """
    _PAD_MODES = {"zeros": 0, "reflect": 1, "replicate": 2, "circular": 3}
    digest_ = _DIGEST
    training_digest_ = _TRAINING_DIGEST

    # py-out-owed: bindings/xcnn_conv_native_door.mojo:331 grouped convolution: per-group Python Arrays between runs
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 bias=True, padding_mode="zeros", random_state=0, input_shape=None, numeric_mode=None, device=None):
        _XCNN(self, "conv_init", (in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode, random_state, input_shape, numeric_mode, device), _XCNN_CONTEXT)

    def set_weights(self, weight, bias=None):
        return _XCNN(self, "conv_set_weights", (weight, bias), _XCNN_CONTEXT)

    def state_dict(self):
        """The layer's parameters by PyTorch's names, as copies.

        Returns
        -------
        dict of str to ndarray
            The names and layouts ``torch.nn.Conv2d`` uses.
        """
        return _XCNN(self, "layer_state_dict", (), _XCNN_CONTEXT)

    def parameters(self):
        """An iterator over the trainable arrays (``weight``, ``bias``), as ``torch.nn.Module.parameters``."""
        return _XCNN(self, "layer_parameters", (), _XCNN_CONTEXT)

    def named_parameters(self):
        """An iterator over ``(name, array)`` pairs with PyTorch's names; copies, as :meth:`state_dict` returns."""
        return _XCNN(self, "layer_named_parameters", (), _XCNN_CONTEXT)

    def load_state_dict(self, state_dict):
        """Load parameters named as :meth:`state_dict` names them.

        Every name the layer has must be given and no other (PyTorch's
        ``strict=True``); shapes are checked before the layer changes.

        Returns
        -------
        self
        """
        return _XCNN(self, "layer_load_state_dict", (state_dict,), _XCNN_CONTEXT)

    def pin_weights(self):
        """Keep `weight_` and `bias_` on the device for `DeviceTensor`
        forwards and backwards. While they are kept there, `weight_` and
        `bias_` are read-only arrays: assign new arrays (or call
        `set_weights`) to change them, and the new values are uploaded on the
        next call. `unpin_weights()` makes them writeable again. Returns
        self."""
        return _XCNN(self, "conv_pin", (), _XCNN_CONTEXT)

    def unpin_weights(self):
        return _XCNN(self, "conv_unpin", (), _XCNN_CONTEXT)

    # lane cnn-resident-glue (G3): the weight gradients of a resident
    # backward stay in this layer's resident arrays (`_gw_dev`, `_gb_dev`)
    # until read; the host value lives under the same name in `__dict__`.
    @property
    def grad_weight_(self):
        return _XCNN(self, "conv_grad_weight", (), _XCNN_CONTEXT)

    @grad_weight_.setter
    def grad_weight_(self, v):
        return _XCNN(self, "conv_grad_weight_set", (v,), _XCNN_CONTEXT)

    @property
    def grad_bias_(self):
        return _XCNN(self, "conv_grad_bias", (), _XCNN_CONTEXT)

    @grad_bias_.setter
    def grad_bias_(self, v):
        return _XCNN(self, "conv_grad_bias_set", (v,), _XCNN_CONTEXT)


    def _params(self, shape):
        """The binding block for ONE group's conv over the (padded) input `shape`."""
        n, c, h, w = shape
        kh, kw = self.kernel_size
        return [n, c // self.groups, h, w, self.out_channels // self.groups, kh, kw, *self.stride, *self._conv_pad,
                *self.dilation, 0, 0, 1 if self.bias else 0, 0]


    _device_io = True


    def forward(self, x):
        return _XCNN(self, "conv_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out, x=None):
        return _XCNN(self, "conv_backward", (grad_out, x), _XCNN_CONTEXT)


    def transform(self, X):
        return _XCNN(self, "conv_transform", (X,), _XCNN_CONTEXT)

    def fit(self, X, y=None):
        """Layers carry their weights from construction; fit only records the input shape."""
        return _XCNN(self, "conv_fit", (X,), _XCNN_CONTEXT)


class Conv1d(Conv2d):
    """1-D convolution layer, as PyTorch's ``nn.Conv1d``, over ``(N, C, L)``.

    The parameters are those of :class:`Conv2d` with one value per
    argument: ``padding`` is an int, 'same' or 'valid'; every
    ``padding_mode`` and ``groups`` are supported.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> conv = mojolearn.Conv1d(4, 8, 5, padding="same")
    >>> y = conv.forward(np.random.default_rng(0).random((2, 4, 32), dtype=np.float32))
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 bias=True, padding_mode="zeros", random_state=0, input_shape=None, numeric_mode=None, device=None):
        _XCNN(self, "conv_init1d", (in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode, random_state, input_shape, numeric_mode, device), _XCNN_CONTEXT)

    def set_weights(self, weight, bias=None):
        return _XCNN(self, "conv_set_weights1d", (weight, bias), _XCNN_CONTEXT)

    def forward(self, x):
        return _XCNN(self, "conv_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out, x=None):
        return _XCNN(self, "conv_backward", (grad_out, x), _XCNN_CONTEXT)

    @property
    def weight1d_(self):
        return _XCNN(self, "conv_weight1d", (), _XCNN_CONTEXT)


class _Pool2d(_Layer):
    """Shared pooling plumbing: (N, C, H, W) float32, floor mode."""
    _kind = None
    _device_io = True
    digest_ = _DIGEST
    training_digest_ = _TRAINING_DIGEST

    def __init__(self, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
                 count_include_pad=True, input_shape=None, numeric_mode=None, device=None):
        _XCNN(self, "pool_init", (kernel_size, stride, padding, dilation, ceil_mode, count_include_pad, None, input_shape, numeric_mode, False, device), _XCNN_CONTEXT)

    def _params(self, shape):
        n, c, h, w = shape
        return [n, c, h, w, *self.kernel_size, *self.stride, *self.padding, *self.dilation, 0, 0,
                1 if self.count_include_pad else 0, 0, 1 if self.ceil_mode else 0, int(self.divisor_override or 0)]



    def transform(self, X):
        return _XCNN(self, "pool_transform", (X,), _XCNN_CONTEXT)

    def fit(self, X, y=None):
        return _XCNN(self, "pool_fit", (X, y), _XCNN_CONTEXT)


class MaxPool2d(_Pool2d):
    """2-D max pooling layer, as PyTorch's ``nn.MaxPool2d``, over ``(N, C, H, W)``.

    The first maximum of a window (in row-major order) wins a tie, and a NaN
    wins. After ``forward``, ``indices_`` holds the flat ``h * W + w`` of
    each winner (PyTorch's ``return_indices`` values); ``backward(grad_out)``
    returns the gradient of the input.

    Parameters
    ----------
    kernel_size : int or (int, int)
    stride : int, (int, int) or None, default None
        None is ``kernel_size``.
    padding : int or (int, int), default 0
    dilation : int or (int, int), default 1
    ceil_mode : bool, default False
    input_shape, numeric_mode, device
        As in :class:`Conv2d`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> pool = mojolearn.MaxPool2d(2)
    >>> y = pool.forward(np.random.default_rng(0).random((2, 3, 8, 8), dtype=np.float32))
    """

    # lane gap-neural-overhead2 (2026-10-02): on the GPU binding the winners
    # stay on the device for the backward (they were downloaded by the
    # forward and uploaded again by the backward); `indices_` downloads them
    # the first time it is read. The same int32 words either way.

    @property
    def indices_(self):
        return _XCNN(self, "pool_indices_get", (), _XCNN_CONTEXT)

    @indices_.setter
    def indices_(self, v):
        _XCNN(self, "pool_indices_set", (v,), _XCNN_CONTEXT)

    def forward(self, x):
        return _XCNN(self, "pool_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out):
        return _XCNN(self, "pool_backward", (grad_out,), _XCNN_CONTEXT)


class AvgPool2d(_Pool2d):
    """2-D average pooling layer, as PyTorch's ``nn.AvgPool2d``, over ``(N, C, H, W)``.

    Parameters
    ----------
    kernel_size : int or (int, int)
    stride : int, (int, int) or None, default None
        None is ``kernel_size``.
    padding : int or (int, int), default 0
    ceil_mode : bool, default False
    count_include_pad : bool, default True
        Count the zero padding in the divisor.
    divisor_override : int or None, default None
        Divide every window by this number instead.
    input_shape, numeric_mode, device
        As in :class:`Conv2d`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> pool = mojolearn.AvgPool2d(2)
    >>> y = pool.forward(np.random.default_rng(0).random((2, 3, 8, 8), dtype=np.float32))
    """

    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
                 divisor_override=None, input_shape=None, numeric_mode=None, device=None):
        _XCNN(self, "pool_init", (kernel_size, stride, padding, 1, ceil_mode, count_include_pad, divisor_override, input_shape, numeric_mode, False, device), _XCNN_CONTEXT)

    def forward(self, x):
        return _XCNN(self, "pool_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out):
        return _XCNN(self, "pool_backward", (grad_out,), _XCNN_CONTEXT)


class _Pool1dMixin:
    def forward(self, x):
        return _XCNN(self, "pool_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out):
        return _XCNN(self, "pool_backward", (grad_out,), _XCNN_CONTEXT)


class MaxPool1d(_Pool1dMixin, MaxPool2d):
    """1-D max pooling layer, as PyTorch's ``nn.MaxPool1d``, over ``(N, C, L)``.

    The parameters are those of :class:`MaxPool2d` with one value per
    argument.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = mojolearn.MaxPool1d(2).forward(np.random.default_rng(0).random((2, 3, 16), dtype=np.float32))
    """

    def __init__(self, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
                 input_shape=None, numeric_mode=None, device=None):
        _XCNN(self, "pool_init", (kernel_size, stride, padding, dilation, ceil_mode, True, None, input_shape, numeric_mode, True, device), _XCNN_CONTEXT)


class AvgPool1d(_Pool1dMixin, AvgPool2d):
    """1-D average pooling layer, as PyTorch's ``nn.AvgPool1d``, over ``(N, C, L)``.

    The parameters are those of :class:`AvgPool2d` with one value per
    argument (no ``divisor_override``).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = mojolearn.AvgPool1d(2).forward(np.random.default_rng(0).random((2, 3, 16), dtype=np.float32))
    """

    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
                 input_shape=None, numeric_mode=None, device=None):
        _XCNN(self, "pool_init", (kernel_size, stride, padding, 1, ceil_mode, count_include_pad, None, input_shape, numeric_mode, True, device), _XCNN_CONTEXT)


class _ReLU(_Layer):
    def __init__(self, numeric_mode=None, device=None):
        _XCNN(self, "relu_init", (numeric_mode, device), _XCNN_CONTEXT)

    def forward(self, x):
        return _XCNN(self, "relu_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out):
        return _XCNN(self, "relu_backward", (grad_out,), _XCNN_CONTEXT)


class _Linear(_Layer):
    """y = x W^T + b on the pinned GEMM (PyTorch nn.Linear, default init)."""

    def __init__(self, in_features, out_features, random_state=0, numeric_mode=None, device=None):
        _XCNN(self, "linear_init", (in_features, out_features, random_state, numeric_mode, device), _XCNN_CONTEXT)

    def forward(self, x):
        return _XCNN(self, "linear_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out):
        return _XCNN(self, "linear_backward", (grad_out,), _XCNN_CONTEXT)


class BatchNorm2d(_Layer):
    """Batch normalization layer, as PyTorch's ``nn.BatchNorm2d``, over ``(N, C, H, W)``.

    In training mode (the default) each channel is normalized by the batch's
    statistics and ``running_mean_`` and ``running_var_`` are updated with
    ``momentum`` (the unbiased variance, as PyTorch); after ``.eval()`` the
    running statistics are used. ``backward(grad_out)`` returns the gradient
    of the input and sets ``grad_weight_`` (gamma) and ``grad_bias_`` (beta).
    :class:`BatchNorm1d` is the same over ``(N, C)`` or ``(N, C, L)``.

    Parameters
    ----------
    num_features : int
        Channels.
    eps : float, default 1e-5
    momentum : float, default 0.1
    affine : bool, default True
        Learn a scale and a shift per channel.
    track_running_stats : bool, default True
    input_shape, numeric_mode, device
        As in :class:`Conv2d`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> bn = mojolearn.BatchNorm2d(3)
    >>> y = bn.forward(np.random.default_rng(0).random((4, 3, 8, 8), dtype=np.float32))
    >>> _ = bn.eval()                  # use the running statistics from now on
    """

    # lane gap-neural-io (2026-10-08, plan gaps-2026-10-08 Section 4): the
    # forward and backward already take resident tensors (`_forward_dev`,
    # `_backward_dev`, behind IDN_LAYER_DEV_IO); the flag tells callers (the
    # board harness among them) to hand x and dy over as `DeviceTensor`s, so
    # a fit no longer moves x, y, dy and dx over the bus. The same entries
    # on the same words: no bit moves.
    _device_io = True
    digest_ = _DIGEST
    training_digest_ = _TRAINING_DIGEST

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True,
                 input_shape=None, numeric_mode=None, device=None):
        return _XCNN(self, "bn_init", (num_features, eps, momentum, affine, track_running_stats, input_shape, numeric_mode, device), _XCNN_CONTEXT)

    def train(self, mode=True):
        return _XCNN(self, "bn_train", (mode,), _XCNN_CONTEXT)

    def eval(self):
        return _XCNN(self, "bn_train", (False,), _XCNN_CONTEXT)

    def state_dict(self):
        """The layer's parameters by PyTorch's names, as copies.

        Returns
        -------
        dict of str to ndarray
            The names and layouts ``torch.nn.BatchNorm2d`` uses.
        """
        return _XCNN(self, "layer_state_dict", (), _XCNN_CONTEXT)

    def parameters(self):
        """An iterator over the trainable arrays (``weight``, ``bias``), as ``torch.nn.Module.parameters``."""
        return _XCNN(self, "layer_parameters", (), _XCNN_CONTEXT)

    def named_parameters(self):
        """An iterator over ``(name, array)`` pairs with PyTorch's names; copies, as :meth:`state_dict` returns."""
        return _XCNN(self, "layer_named_parameters", (), _XCNN_CONTEXT)

    def load_state_dict(self, state_dict):
        """Load parameters named as :meth:`state_dict` names them.

        Every name the layer has must be given and no other (PyTorch's
        ``strict=True``); shapes are checked before the layer changes.

        Returns
        -------
        self
        """
        return _XCNN(self, "layer_load_state_dict", (state_dict,), _XCNN_CONTEXT)

    @property
    def running_mean_(self):
        return _XCNN(self, "bn_running_get", ("running_mean_",), _XCNN_CONTEXT)

    @running_mean_.setter
    def running_mean_(self, v):
        return _XCNN(self, "bn_running_set", ("running_mean_", v), _XCNN_CONTEXT)

    @property
    def running_var_(self):
        return _XCNN(self, "bn_running_get", ("running_var_",), _XCNN_CONTEXT)

    @running_var_.setter
    def running_var_(self, v):
        return _XCNN(self, "bn_running_set", ("running_var_", v), _XCNN_CONTEXT)

    @property
    def grad_weight_(self):
        return _XCNN(self, "bn_grad_get", ("grad_weight_",), _XCNN_CONTEXT)

    @grad_weight_.setter
    def grad_weight_(self, v):
        return _XCNN(self, "bn_grad_set", ("grad_weight_", v), _XCNN_CONTEXT)

    @property
    def grad_bias_(self):
        return _XCNN(self, "bn_grad_get", ("grad_bias_",), _XCNN_CONTEXT)

    @grad_bias_.setter
    def grad_bias_(self, v):
        return _XCNN(self, "bn_grad_set", ("grad_bias_", v), _XCNN_CONTEXT)


    # TOMBSTONE: MOJOLEARN_IDN_CNN_BN_FUSE (DROPPED-noise) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
    # Tried: BatchNorm2d._forward_dev_fused / _backward_dev_relu (the fused entries' glue).
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_BN_FUSE.patch; record in docs/TOMBSTONES.md.

    def forward(self, x):
        return _XCNN(self, "bn_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out):
        return _XCNN(self, "bn_backward", (grad_out,), _XCNN_CONTEXT)


    def transform(self, X):
        return _XCNN(self, "bn_transform", (X,), _XCNN_CONTEXT)

    def fit(self, X, y=None):
        """One training-mode pass over X (updates the running statistics)."""
        return _XCNN(self, "bn_fit", (X,), _XCNN_CONTEXT)


class BatchNorm1d(BatchNorm2d):
    """Batch normalization layer, as PyTorch's ``nn.BatchNorm1d``, over ``(N, C)`` or ``(N, C, L)``.

    The parameters are those of :class:`BatchNorm2d`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = mojolearn.BatchNorm1d(6).forward(np.random.default_rng(0).random((8, 6), dtype=np.float32))
    """


class Dropout2d(_Layer):
    """Channel dropout layer, as PyTorch's ``nn.Dropout2d``, over ``(N, C, H, W)``.

    In training mode each ``(n, c)`` channel is zeroed with probability
    ``p`` and the others are scaled by ``1 / (1 - p)``; after ``.eval()`` the
    layer is the identity. The mask is drawn from a counter-based stream of
    ``random_state`` and the call count, so it is the same on every device
    (it is not PyTorch's stream). ``mask_`` holds the last scale of every
    element.

    Parameters
    ----------
    p : float, default 0.5
        Probability that a channel is zeroed.
    random_state : int, default 0
    input_shape, numeric_mode, device
        As in :class:`Conv2d`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> drop = mojolearn.Dropout2d(0.25, random_state=1)
    >>> y = drop.forward(np.ones((2, 4, 3, 3), np.float32))
    """

    # lane gap-neural-io (2026-10-08): resident x, y and dy already run
    # (`_forward_t`, `x_cnn_map2_m`); the flag lets callers pass them, as
    # BatchNorm2d above. No bit moves.
    _device_io = True
    digest_ = _DIGEST
    training_digest_ = _TRAINING_DIGEST

    def __init__(self, p=0.5, random_state=0, input_shape=None, numeric_mode=None, device=None):
        _XCNN(self, "dropout_init", (p, random_state, input_shape, numeric_mode, device), _XCNN_CONTEXT)

    def train(self, mode=True):
        return _XCNN(self, "dropout_train", (mode,), _XCNN_CONTEXT)

    def eval(self):
        return _XCNN(self, "dropout_train", (False,), _XCNN_CONTEXT)

    # lane gap-neural-overhead2 (2026-10-02): on the GPU binding the mask
    # stays on the device for the backward (it was downloaded by the forward
    # and uploaded again by the backward, a full-size float array each way);
    # `mask_` downloads it the first time it is read. The same words.

    @property
    def mask_(self):
        return _XCNN(self, "dropout_mask_get", (), _XCNN_CONTEXT)

    @mask_.setter
    def mask_(self, v):
        _XCNN(self, "dropout_mask_set", (v,), _XCNN_CONTEXT)

    def forward(self, x):
        return _XCNN(self, "dropout_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out):
        return _XCNN(self, "dropout_backward", (grad_out,), _XCNN_CONTEXT)

    def transform(self, X):
        return _XCNN(self, "dropout_transform", (X,), _XCNN_CONTEXT)

    def fit(self, X, y=None):
        return _XCNN(self, "pool_fit", (X, y), _XCNN_CONTEXT)


class _AdaptivePool(_Layer):
    """PyTorch adaptive pooling: output cell (i, j) reads rows
    [floor(i*H/OH), ceil((i+1)*H/OH)) and columns likewise. An output size
    that divides the input is the plain pooling kernel (kernel = stride =
    input / output; identical windows); any other size is the adaptive
    kernel."""
    _max = False
    digest_ = _DIGEST
    training_digest_ = _TRAINING_DIGEST

    def __init__(self, output_size=1, input_shape=None, numeric_mode=None, device=None):
        _XCNN(self, "adaptive_init", (output_size, input_shape, numeric_mode, device), _XCNN_CONTEXT)

    # lane cnn-resident-glue (G3): with CNN resident grads on (the default),
    # callers (the board harness among them) hand x and dy over as
    # `DeviceTensor`s, as they do for the plain pools, and a dividing size
    # reuses one pool layer (and its resident winner array) per kernel.
    @property
    def _device_io(self):
        return _XCNN(self, "adaptive_device_io", (), _XCNN_CONTEXT)

    @property
    def indices_(self):
        return _XCNN(self, "adaptive_indices_get", (), _XCNN_CONTEXT)

    @indices_.setter
    def indices_(self, v):
        _XCNN(self, "pool_indices_set", (v,), _XCNN_CONTEXT)

    def forward(self, x):
        return _XCNN(self, "adaptive_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out):
        return _XCNN(self, "adaptive_backward", (grad_out,), _XCNN_CONTEXT)

    def transform(self, X):
        return _XCNN(self, "adaptive_transform", (X,), _XCNN_CONTEXT)

    def fit(self, X, y=None):
        return _XCNN(self, "pool_fit", (X, y), _XCNN_CONTEXT)


class AdaptiveAvgPool2d(_AdaptivePool):
    """Adaptive average pooling layer, as PyTorch's ``nn.AdaptiveAvgPool2d``, over ``(N, C, H, W)``.

    Each output cell averages the window PyTorch assigns it; global average
    pooling is ``AdaptiveAvgPool2d(1)``.

    Parameters
    ----------
    output_size : int or (int, int), default 1
        Height and width of the output.
    input_shape, numeric_mode, device
        As in :class:`Conv2d`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = mojolearn.AdaptiveAvgPool2d(1).forward(np.random.default_rng(0).random((2, 8, 7, 7), dtype=np.float32))
    """


class AdaptiveMaxPool2d(_AdaptivePool):
    """Adaptive max pooling layer, as PyTorch's ``nn.AdaptiveMaxPool2d``, over ``(N, C, H, W)``.

    Each output cell is the first maximum (in row-major order) of the window
    PyTorch assigns it, and ``indices_`` holds the winners' positions; global
    max pooling is ``AdaptiveMaxPool2d(1)``.

    Parameters
    ----------
    output_size : int or (int, int), default 1
        Height and width of the output.
    input_shape, numeric_mode, device
        As in :class:`Conv2d`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = mojolearn.AdaptiveMaxPool2d((2, 2)).forward(np.random.default_rng(0).random((2, 8, 7, 7), dtype=np.float32))
    """
    _max = True


class BasicBlock(_Layer):
    """ResNet basic block, as torchvision's ``models.resnet.BasicBlock``.

    A 3 x 3 convolution (with ``stride``), batch norm and ReLU, then a 3 x 3
    convolution and batch norm, added to the input (or to a 1 x 1 convolution
    and batch norm of it when the shape changes), then ReLU. The
    convolutions have no bias, as torchvision's. ``forward`` and
    ``backward`` work over ``(N, C, H, W)``; ``parameters()`` and
    ``named_parameters()`` follow PyTorch.

    Parameters
    ----------
    inplanes : int
        Channels of the input.
    planes : int
        Channels of the output.
    stride : int, default 1
    downsample : None or bool, default None
        Use the 1 x 1 convolution on the shortcut; None decides from the
        shapes.
    random_state : int, default 0
        Seed of the initial weights.
    input_shape, numeric_mode, device
        As in :class:`Conv2d`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> block = mojolearn.BasicBlock(16, 32, stride=2)
    >>> y = block.forward(np.random.default_rng(0).random((2, 16, 8, 8), dtype=np.float32))
    """
    expansion = 1
    _device_io = True
    digest_ = _DIGEST
    training_digest_ = _TRAINING_DIGEST

    # py-out-owed: bindings/xcnn_conv_native_door.mojo:1372 the block composes the layer doors through Python Arrays
    def __init__(self, inplanes, planes, stride=1, downsample=None, random_state=0, input_shape=None,
                 numeric_mode=None, device=None):
        _XCNN(self, "block_init", (inplanes, planes, stride, downsample, random_state, input_shape, numeric_mode, device), _XCNN_CONTEXT)


    def train(self, mode=True):
        return _XCNN(self, "block_train", (mode,), _XCNN_CONTEXT)

    def eval(self):
        return _XCNN(self, "block_train", (False,), _XCNN_CONTEXT)

    # lane gap-neural-overhead2 (2026-10-02): on the GPU binding the block
    # runs on resident device arrays (`_Dev`): x goes up once, y comes down
    # once, and every intermediate (each conv, BN and ReLU output, the sum)
    # stays on the device for the backward, which uploads grad_out once and
    # downloads dx (and the small weight gradients). It used to make about
    # fourteen binding calls each way, each a host round trip of a full
    # activation. The same entries' bodies (the `_m` forms) in the same
    # order on the same words: no bit moves. The sublayers keep their
    # counters, running statistics and gradients; their own host-array
    # state (`_x`) is not filled by the block.


    def forward(self, x):
        return _XCNN(self, "block_forward", (x,), _XCNN_CONTEXT)

    def backward(self, grad_out):
        return _XCNN(self, "block_backward", (grad_out,), _XCNN_CONTEXT)

    def parameters(self):
        """An iterator over the trainable arrays, as ``torch.nn.Module.parameters``.

        The order and the arrays are those of :meth:`named_parameters`."""
        return _XCNN(self, "layer_parameters", (), _XCNN_CONTEXT)

    def named_parameters(self):
        """An iterator over ``(name, array)`` pairs of the trainable arrays.

        The names are torchvision's (``conv1.weight``, ``bn1.weight``,
        ``bn1.bias``, ...); the running statistics are buffers, not
        parameters. The arrays are copies, as :meth:`state_dict` returns."""
        return _XCNN(self, "layer_named_parameters", (), _XCNN_CONTEXT)

    def _parameter_descriptors(self):
        # (layer, weight attribute, gradient attribute) per trainable array,
        # in named_parameters order: what a training loop over the
        # sublayers' gradients reads (tools/identity_lanes/cnn.py).
        return _XCNN(self, "block_parameter_descriptors", (), _XCNN_CONTEXT)

    def state_dict(self):
        """The layer's parameters by PyTorch's names, as copies.

        Returns
        -------
        dict of str to ndarray
            The names and layouts torchvision's ``BasicBlock`` uses.
        """
        return _XCNN(self, "layer_state_dict", (), _XCNN_CONTEXT)

    def load_state_dict(self, state_dict):
        """Load parameters named as :meth:`state_dict` names them.

        Every name the layer has must be given and no other (PyTorch's
        ``strict=True``); shapes are checked before the layer changes.

        Returns
        -------
        self
        """
        return _XCNN(self, "layer_load_state_dict", (state_dict,), _XCNN_CONTEXT)

    def transform(self, X):
        return _XCNN(self, "block_transform", (X,), _XCNN_CONTEXT)

    def fit(self, X, y=None):
        return _XCNN(self, "block_fit", (), _XCNN_CONTEXT)


# glue: the layers' rows of the digest tables, once at class definition (`_digest_fields.declare`, the call the
# CheckMixin base makes for its subclasses; the private bases too, so `rows` finds every class whose ancestry a row
# names)
for _cls in (Conv2d, Conv1d, _Pool2d, MaxPool2d, AvgPool2d, MaxPool1d, AvgPool1d, BatchNorm2d, BatchNorm1d,
             Dropout2d, _AdaptivePool, AdaptiveAvgPool2d, AdaptiveMaxPool2d, BasicBlock):  # glue: the fixed layer classes
    _digest_fields.declare(_cls)
del _cls
# glue: BatchNorm's running statistics stay on the device after a resident training forward (`_run_stale`); the
# digest door reads them back through the layer's own compiled read first (bindings/xcnn_bn_native_door.mojo
# `_sync_running`), so `digest_` hashes the statistics the next eval forward uses (lane nf-leftovers, 2026-12-02)
if "xcnn_unavailable" not in _XCNN_CONTEXT:  # glue: only the compiled entry (a builtin) is ever registered
    _digest_fields.sync(BatchNorm2d, _XCNN, "bn_running_get", ("running_mean_",), "_run_stale", _XCNN_CONTEXT)

# glue: these classes' owner keys and their rows of the device="cpu" answer,
# once at import (the single hub module's one `register` call; each CNN module
# enters its own, lane py-algo-b3).
_native_xcnn_bridge.register(
    xcnn_bn_class=BatchNorm2d, xcnn_block_class=BasicBlock,
    xcnn_maxpool_class=MaxPool2d,
    xcnn_avgpool_class=AvgPool2d, xcnn_pool1d_class=_Pool1dMixin, xcnn_conv1d_class=Conv1d,
    xcnn_conv2d_class=Conv2d, xcnn_relu_class=_ReLU, xcnn_linear_class=_Linear,
    # glue: the family's rows of the device="cpu" answer, generated by the
    # one rule (_device_table.answer) at import; the compiled constructor
    # check reads them (bindings/xcnn_common_door.mojo `xcnn_device_init`).
    xcnn_device_cpu={cls: _device_table.answer(cls) for cls in (
        Conv2d, Conv1d, MaxPool2d, AvgPool2d, MaxPool1d, AvgPool1d, _Pool2d, _ReLU, _Linear,
        BatchNorm2d, BatchNorm1d, Dropout2d, _AdaptivePool, AdaptiveAvgPool2d, AdaptiveMaxPool2d, BasicBlock)},
)


