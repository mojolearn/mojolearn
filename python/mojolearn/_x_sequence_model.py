# SPDX-License-Identifier: Apache-2.0
"""A feed-forward model you assemble layer by layer and train on the GPU."""
# Native model descriptions and numerical execution retain the existing
# Sequential ABI. Each public operation delegates one native call.
import os

from ._optional_numpy import require_numpy
np = require_numpy('_x_sequence_model')
from . import _backend
from ._mode import CheckMixin as _CheckMixin
from . import _digest_rows_neural  # noqa: F401 - the neural estimators' digest rows (lane py-tables-1)

# Description codes (autograd/model.mojo LAYER_*, LOSS_*, ...).
_LAYER = {"linear": 1, "relu": 2, "sigmoid": 3, "tanh": 4, "softmax": 5,
          "layer_norm": 6, "dropout": 7, "residual": 8,
          "reshape": 9, "permute": 10, "flatten": 11, "conv2d": 12, "max_pool2d": 13, "avg_pool2d": 14,
          "conv1d": 15, "max_pool1d": 16, "avg_pool1d": 17, "adaptive_avg_pool1d": 18, "branch": 19,
          "concat": 20, "residual_block": 0, "parallel": 0,
          "silu": 32, "gelu": 33, "softplus": 34, "rms_norm": 35, "rotary": 36, "multiply": 37,
          "narrow": 38, "embedding": 39, "attention": 40, "rnn": 41, "lstm": 41, "gru": 41, "gated": 0,
          "selective_scan": 42, "ssd_scan": 43, "trapezoid_scan": 44,
          "lm_head": 45,
          # nn-attention begin: autograd/nn_attention.mojo; the encoder and decoder layers and stacks are
          # containers (code 0) written from existing layers by the description door
          "multihead_attention": 67, "positional_encoding": 72,
          "transformer_encoder_layer": 0, "transformer_decoder_layer": 0,
          "transformer_encoder": 0, "transformer_decoder": 0,
          # nn-attention end
          "batch_norm1d": 46, "batch_norm2d": 46,  # lm_head (lane neural-blocks-3-lm)
          # nn-conv begin
          "conv_transpose1d": 56, "conv_transpose2d": 57, "adaptive_avg_pool2d": 58,
          "adaptive_max_pool2d": 59, "adaptive_max_pool1d": 60, "global_max_pool": 61,
          "zero_pad1d": 62, "zero_pad2d": 62, "constant_pad1d": 62, "constant_pad2d": 62,
          "reflection_pad1d": 63, "reflection_pad2d": 63, "replication_pad1d": 64, "replication_pad2d": 64,
          "upsample": 65, "pixel_shuffle": 66, "pixel_unshuffle": 66,
          # nn-conv end
          # nn-activations begin
          "identity": 47, "leaky_relu": 48, "elu": 49, "prelu": 50, "mish": 51, "hardswish": 52,
          "hardsigmoid": 53,
          # nn-activations end
          # nn-norms begin
          "group_norm": 54, "instance_norm1d": 55, "instance_norm2d": 55,
          # nn-norms end
          # nn-losses-2 begin
          "log_softmax": 77, "projected_lstm": 78,
          # nn-losses-2 end
          # nn-conv3d begin
          "conv3d": 73, "max_pool3d": 74, "avg_pool3d": 75, "adaptive_avg_pool3d": 76,
          # nn-conv3d end
          # nn-layers-3d begin (autograd/nn_layers3d.mojo; batch_norm3d and instance_norm3d are 46 and 55 with dims 3)
          "conv_transpose3d": 79, "upsample3d": 80, "batch_norm3d": 46, "instance_norm3d": 55,
          # nn-layers-3d end
          # nn-3d-infer begin
          "flip": 81,
          # nn-3d-infer end
          # fft-3 begin (autograd/nn_afno.mojo)
          "afno2d": 82,
          # fft-3 end
          # nn-extra begin (autograd/nn_extra.mojo)
          "relu6": 83, "hardtanh": 84, "selu": 85, "celu": 86, "softsign": 87, "tanhshrink": 88,
          "logsigmoid": 89, "hardshrink": 90, "softshrink": 91, "threshold": 92, "softmin": 93, "glu": 94,
          # nn-extra end
          # p090n-blocks begin (autograd/nn_block_kinds.mojo)
          "mamba1_block": 95, "mamba2_block": 96, "mamba3_block": 97, "transformer_block": 98,
          # p090n-blocks end
          # p090n-kinds2 begin (autograd/nn_moe.mojo)
          "moe": 99,
          # p090n-kinds2 end
          # nf-leftovers-2 begin (autograd/nn_graph_kinds.mojo)
          "gcn_conv": 100, "sage_conv": 101, "gat_conv": 102, "gin_conv": 103, "spectral_conv1d": 104,
          # nf-leftovers-2 end
          }
_LOSS = {"mse": 0, "cross_entropy": 1, "bce_with_logits": 2, "huber": 3, "token_cross_entropy": 4,
         # nn-losses begin
         "l1": 5, "smooth_l1": 6, "nll": 7, "kl_div": 8,
         # nn-losses-2 begin
         "ctc": 9,
         # nn-losses-2 end
         # nn-unet-2 begin (autograd/model.mojo LOSS_DICE, LOSS_DICE_CE)
         "dice": 10, "dice_ce": 11,
         # nn-unet-2 end
         # lane p090n-optim begin (autograd/model.mojo LOSS_BCE .. LOSS_HINGE_EMBEDDING)
         "bce": 12, "poisson_nll": 13, "soft_margin": 14, "multilabel_soft_margin": 15, "hinge_embedding": 16,
         # lane p090n-optim end
         "multi_margin": 17,  # lane p090n-loss2 (autograd/nn_losses3_ops.mojo LOSS_MULTI_MARGIN)
         }
_REDUCTION = {"mean": 0, "sum": 1, "batchmean": 2}
# nn-losses end
_TARGET_DENSE, _TARGET_CODES, _TARGET_CODE_VALUES = 0, 1, 2
_SCHED = {"constant": 0, "step": 1, "exponential": 2,
          # lane nn-optim begin (autograd/nn_optim.mojo NN_SCHED_*)
          "multi_step": 3, "cosine": 4, "cosine_warm_restarts": 5, "linear_warmup": 6, "one_cycle": 7,
          "reduce_on_plateau": 8,
          # lane nn-optim end
          # lane p090n-optim begin (autograd/nn_optim.mojo NN_SCHED_LINEAR .. NN_SCHED_WARMUP_COSINE)
          "linear": 9, "constant_factor": 10, "polynomial": 11, "cyclic": 12, "warmup_cosine": 13,
          # lane p090n-optim end
          }
_OUT_RAW, _OUT_SOFTMAX, _OUT_SIGMOID, _OUT_PROBA2, _OUT_ARGMAX, _OUT_THRESHOLD = 0, 1, 2, 3, 4, 5
# sequence/ops.mojo OPT_*: "momentum" is SGD with a momentum buffer.
_OPT = {"sgd": 0, "momentum": 0, "adam": 1, "adamw": 2,
        # lane nn-optim begin (autograd/nn_optim.mojo NN_OPT_*)
        "rmsprop": 3, "adagrad": 4, "lamb": 10, "adafactor": 11,
        # lane nn-optim end
        # lane p090n-optim begin (autograd/nn_optim.mojo NN_OPT_ADAMAX .. NN_OPT_ADADELTA)
        "adamax": 8, "nadam": 9, "radam": 12, "adadelta": 13,
        # lane p090n-optim end
        }
# core/cast_in.mojo CAST_KIND_* and item size -> the classes_ dtype of a
# loaded checkpoint
_CLASS_DTYPE = {(0, 1): "u1", (0, 2): "u2", (0, 4): "u4", (0, 8): "u8",
                (1, 1): "i1", (1, 2): "i2", (1, 4): "i4", (1, 8): "i8",
                (2, 2): "f2", (2, 4): "f4", (2, 8): "f8", (3, 1): "?"}


def _training_field(name, doc):
    # glue (lane p090n-resident): params_ and the optimizer buffers as properties over the instance dictionary. On a
    # device, train_step keeps them on the device between calls; a read or an assignment first writes the last
    # steps back into the model's arrays (one native call, bindings/sequential_step_pack.mojo), then reads or
    # writes the dictionary entry.
    def read(self):
        return _SEQUENTIAL_ENTRY(self, "settled_field", (name,), _SEQUENTIAL_CONTEXT)

    def write(self, value):
        _SEQUENTIAL_ENTRY(self, "assign_field", (name, value, False), _SEQUENTIAL_CONTEXT)

    def remove(self):
        _SEQUENTIAL_ENTRY(self, "assign_field", (name, None, True), _SEQUENTIAL_CONTEXT)

    return property(read, write, remove, doc)


def _settled_read(name):
    # glue (lane p090n-resident): an inherited read of the fitted state (the digests) after the training session's
    # last steps are written back into the model's arrays (one native call before the inherited one)
    inherited = getattr(_CheckMixin, name)

    def read(self):
        _SEQUENTIAL_ENTRY(self, "settled_state", (), _SEQUENTIAL_CONTEXT)
        return inherited.fget(self)

    return property(read, None, None, inherited.__doc__)


class Sequential(_CheckMixin):
    """A feed-forward model built layer by layer and trained on the GPU.

    Add layers with :meth:`add` (or the shortcuts :meth:`linear`,
    :meth:`relu`, ...), choose the loss and optimizer with :meth:`compile`,
    then call :meth:`fit`. Parameter initialization, shuffling, batching, the
    forward and backward passes and the optimizer all run natively on the
    device.

    In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
    For the same data and seed, the trained parameters and the predictions
    of a ``Sequential`` model are the same on every vendor.

    Parameters
    ----------
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode. None uses the library default.
    input_shape : tuple of int or None, default None
        The shape of one sample, for example ``(channels, height, width)``.
        None takes it from ``X`` at fit. With an input shape, ``fit`` and
        ``predict`` also accept a 2-D ``X`` whose rows hold each sample's
        values in row-major order.

    A ``linear`` layer acts on the last axis of each sample. The model's
    output must be one vector per sample: end a model on images or
    sequences with :meth:`flatten` and a ``linear`` layer. A segmentation
    model, one that ends in a ``conv1d``, ``conv2d`` or ``conv3d`` layer and is compiled
    with ``loss="dice"`` or ``loss="dice_ce"`` (or built by :func:`UNet`),
    outputs that layer's ``(channels, *spatial)`` values, flat per sample in
    row-major order.

    Attributes
    ----------
    params_ : ndarray of float32
        All trained parameters as one flat vector, layers in order (a linear
        layer's weight ``(in, out)`` row-major, then its bias; a layer norm's
        weight, then its bias; a conv2d layer's weight
        ``(out_channels, in_channels, kernel_size, kernel_size)`` row-major,
        then its bias).
    loss_curve_ : list of float
        Mean training loss of every epoch.
    optimizer_m_ : ndarray of float32
        The optimizer's first-moment state after the last step, laid out as
        ``params_`` (the momentum buffer for ``'sgd'`` and ``'momentum'``, Adam's running
        mean of the gradient for ``'adam'`` and ``'adamw'``). Not set on a
        model loaded from an export.
    optimizer_v_ : ndarray of float32
        The optimizer's second-moment state, laid out as ``params_`` (Adam's
        running mean of the squared gradient). Not set on a model loaded
        from an export.
    optimizer_w_ : ndarray of float32 or None
        The momentum buffer of ``'rmsprop'`` with ``centered=True``, laid
        out as ``params_`` (its gradient average is ``optimizer_m_``);
        None for every other optimizer.
    n_iter_ : int
        Number of epochs run.
    fit_loop_ : tuple of (int, float)
        The number of epochs the last ``fit`` call ran and the time in
        milliseconds its epoch loop took, from the start of the first epoch
        to the end of the last.
    n_features_in_ : int
        Number of input features.
    classes_ : ndarray
        Sorted class labels (``cross_entropy``, ``nll`` and ``bce_with_logits`` only).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((256, 4), dtype=np.float32)
    >>> y = (X[:, 0] - 2 * X[:, 1]) + (0.5 * X[:, 2] + 3 * X[:, 3])
    >>> model = mojolearn.Sequential().linear(16).relu().linear(1)
    >>> model = model.compile(loss="mse", optimizer="adam", lr=0.01)
    >>> model = model.fit(X, y, epochs=20, batch_size=32, seed=0)
    >>> pred = model.predict(X)

    A classifier with class probabilities:

    >>> labels = (X[:, 0] > X[:, 1]).astype(np.int64)
    >>> clf = mojolearn.Sequential().linear(16).relu().linear(2)
    >>> clf = clf.compile(loss="cross_entropy", optimizer="adam", lr=0.01)
    >>> clf = clf.fit(X, labels, epochs=20, batch_size=32, seed=0)
    >>> proba = clf.predict_proba(X)
    """

    params_ = _training_field("params_", "All trained parameters as one flat float32 vector, layers in order.")
    optimizer_m_ = _training_field("optimizer_m_", "The optimizer's first-moment state, laid out as ``params_``.")
    optimizer_v_ = _training_field("optimizer_v_", "The optimizer's second-moment state, laid out as ``params_``.")
    optimizer_w_ = _training_field(
        "optimizer_w_", "The momentum buffer of centered ``'rmsprop'``, laid out as ``params_``; None otherwise.")
    digest_ = _settled_read("digest_")
    training_digest_ = _settled_read("training_digest_")

    def __getstate__(self):
        # glue (lane p090n-resident): pickling and copying read the instance dictionary after the training
        # session's last steps are written back into it (one native call)
        return _SEQUENTIAL_ENTRY(self, "settled_state", (), _SEQUENTIAL_CONTEXT)

    def __init__(self, numeric_mode=None, *, input_shape=None, device=None):
        return _SEQUENTIAL_ENTRY(self, "construct", (numeric_mode, input_shape, device), _SEQUENTIAL_CONTEXT)

    # ------------------------------------------------------------ building
    def add(self, kind, *args, **kwargs):
        """Append a layer and return the model.

        Parameters
        ----------
        kind : str or layer object
            One of ``'linear'`` (``units``, ``bias=True``), ``'relu'``,
            ``'sigmoid'``, ``'tanh'``, ``'softmax'``, ``'layer_norm'``
            (``eps=1e-5``), ``'dropout'`` (``p``), ``'residual'``
            (``source=-1``: add the output
            of layer ``source``, or the model input for -1, to the current
            output), ``'reshape'`` (``shape``), ``'permute'`` (``axes``),
            ``'flatten'``, ``'conv2d'`` (``out_channels``, ``kernel_size``,
            ``stride=1``, ``padding=0``, ``bias=True``), ``'max_pool2d'``
            or ``'avg_pool2d'`` (``kernel_size``, ``stride=None``),
            or the name of any other layer method of this class
            (``'conv1d'``, ``'max_pool1d'``, ``'avg_pool1d'``,
            ``'adaptive_avg_pool1d'``, ``'branch'``, ``'concat'``,
            ``'residual_block'``, ``'parallel'``, ``'gated'``, ``'silu'``,
            ``'gelu'``, ``'softplus'``, ``'rms_norm'``, ``'rotary'``,
            ``'multiply'``, ``'narrow'``, ``'embedding'``, ``'attention'``,
            ``'lstm'``, ``'projected_lstm'`` (LSTM with ``proj_size``), ``'gru'``, ``'rnn'``, ``'batch_norm1d'``,
            ``'batch_norm2d'``, ``'selective_scan'``, ``'ssd_scan'``,
            ``'trapezoid_scan'``, ``'lm_head'``,
            ``'multihead_attention'``, ``'positional_encoding'``,
            ``'transformer_encoder_layer'``, ``'transformer_decoder_layer'``,
            ``'transformer_encoder'``, ``'transformer_decoder'``,
            ``'conv_transpose1d'``, ``'conv_transpose2d'``,
            ``'adaptive_avg_pool2d'``, ``'adaptive_max_pool2d'``,
            ``'adaptive_max_pool1d'``, ``'global_max_pool'``, ``'zero_pad1d'``,
            ``'zero_pad2d'``, ``'constant_pad1d'``, ``'constant_pad2d'``,
            ``'reflection_pad1d'``, ``'reflection_pad2d'``,
            ``'replication_pad1d'``, ``'replication_pad2d'``, ``'upsample'``,
            ``'pixel_shuffle'``, ``'pixel_unshuffle'``, ``'identity'``,
            ``'leaky_relu'``, ``'elu'``, ``'prelu'``, ``'mish'``,
            ``'hardswish'``, ``'hardsigmoid'``, ``'group_norm'``,
            ``'instance_norm1d'``, ``'instance_norm2d'``,
            ``'log_softmax'``, ``'conv3d'``, ``'max_pool3d'``, ``'avg_pool3d'``,
            ``'adaptive_avg_pool3d'``, ``'conv_transpose3d'``, ``'upsample3d'``,
            ``'batch_norm3d'``, ``'instance_norm3d'``, ``'flip'``, ``'afno2d'``,
            ``'relu6'``, ``'hardtanh'``, ``'selu'``, ``'celu'``, ``'softsign'``,
            ``'tanhshrink'``, ``'logsigmoid'``, ``'hardshrink'``, ``'softshrink'``,
            ``'threshold'``, ``'softmin'``, ``'glu'``, ``'mamba1_block'``,
            ``'mamba2_block'``, ``'mamba3_block'``, ``'transformer_block'``,
            ``'moe'``, ``'gcn_conv'``, ``'sage_conv'``, ``'gat_conv'``, ``'gin_conv'``,
            ``'spectral_conv1d'``), or a
            layer object (:class:`Conv3d`, :class:`ConvTranspose2d`, :class:`ConvTranspose3d`,
            :class:`Upsample`, :class:`AFNO2D`) on its own, with that
            method's arguments.
        *args, **kwargs
            The layer's arguments, as listed for ``kind``.

        Returns
        -------
        Sequential
            The model, so calls chain.

        Examples
        --------
        >>> import mojolearn
        >>> model = mojolearn.Sequential().add("linear", 8).add("relu").add("linear", 1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", (kind, args, kwargs), _SEQUENTIAL_CONTEXT)

    def _linear(self, units, bias=True):
        return _SEQUENTIAL_ENTRY(self, "add", ("linear", (units, bias), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def _residual(self, source=-1):
        return _SEQUENTIAL_ENTRY(self, "add", ("residual", (source,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def linear(self, units, bias=True):
        """Append a fully connected layer with ``units`` outputs."""
        return _SEQUENTIAL_ENTRY(self, "add", ("linear", (units, bias), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def relu(self):
        """Append a ReLU activation."""
        return _SEQUENTIAL_ENTRY(self, "add", ("relu", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def sigmoid(self):
        """Append a logistic sigmoid activation."""
        return _SEQUENTIAL_ENTRY(self, "add", ("sigmoid", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def tanh(self):
        """Append a hyperbolic tangent activation."""
        return _SEQUENTIAL_ENTRY(self, "add", ("tanh", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def softmax(self):
        """Append a row-wise softmax."""
        return _SEQUENTIAL_ENTRY(self, "add", ("softmax", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    # nn-losses-2 begin
    def log_softmax(self, dim=-1):
        """Append a log-softmax (PyTorch's ``nn.LogSoftmax``):
        ``x - log(sum(exp(x)))`` along ``dim``, computed stably (the
        maximum is subtracted before the exponentials).

        Parameters
        ----------
        dim : int, default -1
            The axis, counted as in PyTorch with the batch axis as axis 0:
            ``-1`` is the last axis of each sample, ``1`` the first. The
            batch axis itself cannot be normalized.

        Its output is log-probabilities, the input of the ``nll``,
        ``kl_div`` and ``ctc`` losses (:meth:`compile`). A model whose
        samples are ``(length, classes)`` and that ends in
        ``log_softmax()`` gives each step's log-probabilities, the input
        of ``ctc``; its predictions are those ``length * classes`` values
        of each sample, flat.

        Example::

            model = mojolearn.Sequential().linear(16).relu().linear(3).log_softmax()
            model.compile(loss="nll")
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("log_softmax", (dim,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # nn-losses-2 end

    def layer_norm(self, eps=1e-5):
        """Append a layer normalization with a learned weight and bias."""
        return _SEQUENTIAL_ENTRY(self, "add", ("layer_norm", (eps,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def dropout(self, p):
        """Append dropout with drop probability ``p`` (active in fit only)."""
        return _SEQUENTIAL_ENTRY(self, "add", ("dropout", (p,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def residual(self, source=-1):
        """Add the output of layer ``source`` (-1: the model input) to the current output."""
        return _SEQUENTIAL_ENTRY(self, "add", ("residual", (source,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def reshape(self, shape):
        """Append a reshape of each sample to ``shape`` (up to 6
        dimensions, one of them -1 to infer it)."""
        return _SEQUENTIAL_ENTRY(self, "add", ("reshape", (shape,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def permute(self, axes):
        """Append a reordering of each sample's axes: output axis ``k`` is
        input axis ``axes[k]`` (axes count from 0 within a sample)."""
        return _SEQUENTIAL_ENTRY(self, "add", ("permute", (axes,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def flatten(self):
        """Append a flattening of each sample into one vector."""
        return _SEQUENTIAL_ENTRY(self, "add", ("flatten", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def conv2d(self, out_channels, kernel_size, stride=1, padding=0, bias=True, groups=1):
        """Append a 2-D convolution of ``(channels, height, width)``
        samples with ``out_channels`` square ``kernel_size`` kernels,
        ``stride`` and zero ``padding`` on every side. With ``groups``
        greater than 1 the channels split into ``groups`` equal blocks and
        each block of outputs sees only its block of inputs (``groups``
        equal to the input channels is a depthwise convolution); the weight
        is ``(out_channels, channels // groups, kernel_size, kernel_size)``.

        Example::

            model.conv2d(32, 3, padding=1, groups=32)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("conv2d", (out_channels, kernel_size, stride, padding, bias, groups), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def max_pool2d(self, kernel_size, stride=None):
        """Append a max pooling of ``(channels, height, width)`` samples
        over square ``kernel_size`` windows, ``stride`` apart (by default
        ``kernel_size``)."""
        return _SEQUENTIAL_ENTRY(self, "add", ("max_pool2d", (kernel_size, stride), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def avg_pool2d(self, kernel_size, stride=None):
        """Append an average pooling of ``(channels, height, width)``
        samples over square ``kernel_size`` windows, ``stride`` apart (by
        default ``kernel_size``)."""
        return _SEQUENTIAL_ENTRY(self, "add", ("avg_pool2d", (kernel_size, stride), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def conv1d(self, out_channels, kernel_size, stride=1, padding=0, bias=True, groups=1):
        """Append a 1-D convolution of ``(channels, length)`` samples with
        ``out_channels`` kernels of length ``kernel_size``, ``stride`` and
        ``padding`` zeros at both ends. With ``groups`` greater than 1 the
        channels split into ``groups`` equal blocks, each block of outputs
        seeing only its block of inputs; the weight is ``(out_channels,
        channels // groups, kernel_size)``. A ``kernel_size`` of 1 is a
        pointwise (bottleneck) convolution.

        Example::

            model.conv1d(32, 7, padding=3)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("conv1d", (out_channels, kernel_size, stride, padding, bias, groups), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def max_pool1d(self, kernel_size, stride=None, padding=0):
        """Append a max pooling of ``(channels, length)`` samples over
        windows of ``kernel_size``, ``stride`` apart (by default
        ``kernel_size``), with ``padding`` positions at both ends that are
        never chosen (at most ``kernel_size // 2``), as PyTorch's
        ``nn.MaxPool1d``.

        Example::

            model.conv1d(16, 3, padding=1).relu().max_pool1d(2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("max_pool1d", (kernel_size, stride, padding), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def avg_pool1d(self, kernel_size, stride=None, padding=0):
        """Append an average pooling of ``(channels, length)`` samples over
        windows of ``kernel_size``, ``stride`` apart (by default
        ``kernel_size``), with ``padding`` zeros at both ends counted in each
        window (at most ``kernel_size // 2``), as PyTorch's
        ``nn.AvgPool1d`` with ``count_include_pad=True``.

        Example::

            model.avg_pool1d(3, stride=1, padding=1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("avg_pool1d", (kernel_size, stride, padding), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def adaptive_avg_pool1d(self, output_size=1):
        """Append an average pooling of ``(channels, length)`` samples to
        ``(channels, output_size)``: each output is the mean of one of
        ``output_size`` equal windows, so ``output_size`` must divide the
        length. ``output_size=1`` is the global average over the length.

        Example: global average pooling before a classifier head::

            model.conv1d(32, 3, padding=1).relu().adaptive_avg_pool1d(1).flatten().linear(2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("adaptive_avg_pool1d", (output_size,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    # nn-conv3d begin
    def conv3d(self, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        """Append a 3-D convolution of ``(channels, depth, height, width)``
        samples, as PyTorch's ``nn.Conv3d`` with zero padding.

        Parameters
        ----------
        out_channels : int
            The number of output channels.
        kernel_size : int or tuple of 3 ints
            The window along depth, height and width.
        stride : int or tuple of 3 ints, default 1
            The step between windows.
        padding : int, tuple of 3 ints, 'valid' or 'same', default 0
            Zeros added at both ends of each axis; ``'same'`` (stride 1)
            pads ``dilation * (kernel_size - 1) // 2`` on each side, an odd
            total being refused.
        dilation : int or tuple of 3 ints, default 1
            The spacing between kernel taps.
        groups : int, default 1
            With ``groups`` greater than 1 the channels split into
            ``groups`` equal blocks and each block of outputs sees only its
            block of inputs; it divides the input channels and
            ``out_channels``.
        bias : bool, default True
            Add a learned per-channel bias.

        The weight is ``(out_channels, channels // groups, kd, kh, kw)``
        and, as in PyTorch, the weight and bias start uniform in
        ``[-1/sqrt(fan_in), 1/sqrt(fan_in)]`` with ``fan_in = channels //
        groups * kd * kh * kw``.

        Example::

            model = (mojolearn.Sequential(input_shape=(1, 16, 16, 16))
                     .conv3d(8, 3, padding=1).relu().max_pool3d(2)
                     .adaptive_avg_pool3d(1).flatten().linear(2))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("conv3d", (out_channels, kernel_size, stride, padding, dilation, groups, bias), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def max_pool3d(self, kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False):
        """Append a max pooling of ``(channels, depth, height, width)``
        samples, as PyTorch's ``nn.MaxPool3d``.

        Each output is the largest value of its window; padded positions
        are never chosen, and of tied values the first in (depth, height,
        width) order receives the gradient.

        Parameters
        ----------
        kernel_size : int or tuple of 3 ints
            The window along depth, height and width.
        stride : int, tuple of 3 ints or None, default None
            The step between windows; None is ``kernel_size``.
        padding : int or tuple of 3 ints, default 0
            Positions added at both ends of each axis, at most half of the
            window.
        dilation : int or tuple of 3 ints, default 1
            The spacing between window taps.
        return_indices : bool, default False
            ``True`` is refused: the layer returns the pooled values only.
        ceil_mode : bool, default False
            Round the output sizes up instead of down.

        Example::

            model.max_pool3d(2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("max_pool3d", (kernel_size, stride, padding, dilation, return_indices, ceil_mode), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def avg_pool3d(self, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
                   divisor_override=None):
        """Append an average pooling of ``(channels, depth, height, width)``
        samples, as PyTorch's ``nn.AvgPool3d``.

        Parameters
        ----------
        kernel_size : int or tuple of 3 ints
            The window along depth, height and width.
        stride : int, tuple of 3 ints or None, default None
            The step between windows; None is ``kernel_size``.
        padding : int or tuple of 3 ints, default 0
            Zeros added at both ends of each axis, at most half of the
            window.
        ceil_mode : bool, default False
            Round the output sizes up instead of down.
        count_include_pad : bool, default True
            Count the zero padding in each window's size.
        divisor_override : int or None, default None
            When given, the divisor of every window.

        Example::

            model.avg_pool3d(2, stride=2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("avg_pool3d", (kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def adaptive_avg_pool3d(self, output_size):
        """Append an average pooling of ``(channels, depth, height, width)``
        samples to ``(channels, *output_size)``, as PyTorch's
        ``nn.AdaptiveAvgPool3d``: output ``(i, j, k)`` is the mean of depths
        ``floor(i * D / OD)`` up to ``ceil((i + 1) * D / OD)`` and the heights
        and widths likewise, so ``output_size=1`` is the global average over
        each volume and output sizes that divide the input's make equal
        tiles.

        Parameters
        ----------
        output_size : int or tuple of 3 ints
            The output depth, height and width.

        Example::

            model.adaptive_avg_pool3d(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("adaptive_avg_pool3d", (output_size,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # nn-conv3d end

    # nn-layers-3d begin
    def conv_transpose3d(self, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1,
                         bias=True, dilation=1):
        """Append a transposed 3-D convolution of ``(channels, depth,
        height, width)`` samples, as PyTorch's ``nn.ConvTranspose3d``: the
        adjoint of :meth:`conv3d` with the same weight, stride, padding and
        dilation (a learned upsampling in a 3-D decoder). Each output size
        is ``(in - 1) * stride - 2 * padding + dilation * (kernel - 1) +
        output_padding + 1``.

        Parameters
        ----------
        out_channels : int
            Channels of the output.
        kernel_size : int or tuple of 3 ints
            The window along depth, height and width.
        stride : int or tuple of 3 ints, default 1
            The step between the input positions in the output.
        padding : int or tuple of 3 ints, default 0
            Positions removed at both ends of each output axis.
        output_padding : int or tuple of 3 ints, default 0
            Positions added at the end of each output axis, smaller than
            the stride (at most 127).
        groups : int, default 1
            Channel groups; divides the input channels and
            ``out_channels``.
        bias : bool, default True
            Add a learned bias per output channel.
        dilation : int or tuple of 3 ints, default 1
            The spacing between kernel taps (at most 127).

        Its weight is ``(in_channels, out_channels // groups, kd, kh, kw)``,
        PyTorch's layout and initialization.

        Example::

            model.conv_transpose3d(8, 2, stride=2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("conv_transpose3d", (out_channels, kernel_size, stride, padding, output_padding, groups, bias, dilation), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def upsample3d(self, size=None, scale_factor=None, mode="nearest", align_corners=None):
        """Append an upsampling of ``(channels, depth, height, width)``
        samples, as PyTorch's ``nn.Upsample`` on volumes.

        Parameters
        ----------
        size : int, tuple of 3 ints or None, default None
            The output depth, height and width (an int for all three).
        scale_factor : float or None, default None
            The factor of every axis; give either ``size`` or
            ``scale_factor``.
        mode : {'nearest', 'trilinear'}, default 'nearest'
            The interpolation.
        align_corners : bool or None, default None
            With ``'trilinear'``: align the corner voxels of input and
            output.

        ``upsample(mode='trilinear')`` appends the same layer.

        Example::

            model.upsample3d(scale_factor=2, mode="trilinear", align_corners=True)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("upsample3d", (size, scale_factor, mode, align_corners), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def batch_norm3d(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        """Append a batch normalization of ``(channels, depth, height,
        width)`` samples, as PyTorch's ``nn.BatchNorm3d``: each channel is
        normalized over the batch and its voxels, with a learned scale and
        shift and running statistics used by :meth:`predict`.

        Parameters
        ----------
        num_features : int
            The channels of the input.
        eps : float, default 1e-5
            Added to the variance.
        momentum : float, default 0.1
            The running statistics' update weight, in [0, 1]; ``None`` (a
            cumulative average) is refused.
        affine, track_running_stats : bool, default True
            PyTorch's options; only ``True`` is supported.

        Example::

            model.conv3d(8, 3, padding=1).batch_norm3d(8).relu()
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("batch_norm3d", (num_features, eps, momentum, affine, track_running_stats), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def instance_norm3d(self, num_features, eps=1e-5, momentum=0.1, affine=False, track_running_stats=False):
        """Append an instance normalization of ``(channels, depth, height,
        width)`` samples, as PyTorch's ``nn.InstanceNorm3d``: each channel
        of each sample is normalized over its voxels.

        Parameters
        ----------
        num_features : int
            The channels of the input.
        eps : float, default 1e-5
            Added to the variance.
        momentum : float, default 0.1
            The running statistics' update weight, in [0, 1].
        affine : bool, default False
            Learn a scale and shift per channel.
        track_running_stats : bool, default False
            Keep running statistics for :meth:`predict`.

        Example::

            model.conv3d(8, 3, padding=1).instance_norm3d(8, affine=True)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("instance_norm3d", (num_features, eps, momentum, affine, track_running_stats), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # nn-layers-3d end

    def branch(self, source=-1):
        """Append a layer whose output is the output of layer ``source``
        (-1: the model input), so the layers after it start a new branch
        from that point.

        Example: two heads read the same features (layer 1)::

            model.linear(32).relu().linear(8).branch(1).linear(4).concat([2, 4])
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("branch", (source,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def concat(self, sources, axis=0):
        """Append the outputs of the layers ``sources`` (1 to 6 layer
        indices, -1 for the model input) joined along sample axis ``axis``
        (0: the first axis, the channels; 1 joins the features of
        ``(length, features)`` samples). The other axes must agree.

        Example: join the outputs of layers 0 and 2 along the channels::

            model.conv1d(8, 3, padding=1).relu().conv1d(8, 5, padding=2).concat([0, 2])
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("concat", (sources, axis), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def residual_block(self, body, shortcut=None):
        """Append a residual block: ``body(h) + shortcut(h)``, where ``h`` is
        the current output and ``shortcut`` is the identity when None.

        Parameters
        ----------
        body : Sequential
            The layers of the main path, for example two convolutions.
        shortcut : Sequential or None, default None
            The layers applied to the block's input before the addition,
            typically a ``conv1d`` of kernel size 1 when the body changes
            the number of channels. Its output must have the body's shape.

        The layers of ``body`` and ``shortcut`` are copied into this model
        (they take their place in :attr:`layers` and in the parameter
        names); the two models themselves are not changed or trained.

        Examples
        --------
        >>> import mojolearn
        >>> body = mojolearn.Sequential().conv1d(16, 3, padding=1).relu().conv1d(16, 3, padding=1)
        >>> model = mojolearn.Sequential(input_shape=(4, 32)).conv1d(16, 1)
        >>> model = model.residual_block(body).relu()
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("residual_block", (body, shortcut), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def parallel(self, *branches):
        """Append parallel branches whose outputs are joined along the
        channels: each branch (a ``Sequential``) reads the current output,
        and the result is their outputs concatenated in order along the
        first axis of each sample. An empty branch passes its input
        through. 1 to 6 branches; their outputs must agree outside the
        channel axis.

        The branches' layers are copied into this model; the branch
        models themselves are not changed or trained.

        Examples
        --------
        >>> import mojolearn
        >>> a = mojolearn.Sequential().conv1d(8, 9, padding=4)
        >>> b = mojolearn.Sequential().conv1d(8, 5, padding=2)
        >>> c = mojolearn.Sequential().max_pool1d(3, stride=1, padding=1).conv1d(8, 1)
        >>> model = mojolearn.Sequential(input_shape=(4, 32)).parallel(a, b, c).relu()
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("parallel", branches, _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def silu(self):
        """Append a SiLU (swish) activation, ``x * sigmoid(x)``, as PyTorch's
        ``nn.SiLU``.

        Example::

            model.linear(64).silu()
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("silu", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def gelu(self, approximate="none"):
        """Append a GELU activation: ``x * Phi(x)`` with the normal CDF
        ``Phi`` (``approximate='none'``), or its tanh approximation
        (``approximate='tanh'``), as PyTorch's ``nn.GELU``.

        Example::

            model.linear(256).gelu(approximate="tanh")
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("gelu", (approximate,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def softplus(self):
        """Append a softplus activation, ``log(1 + exp(x))``.

        Example: positive step sizes for a state-space scan::

            model.linear(64).softplus()
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("softplus", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    # nn-activations begin
    def identity(self):
        """Append an identity layer, which returns its input unchanged
        (PyTorch's ``nn.Identity``).

        It is a placeholder: put it where a module may later be switched off,
        or swapped for another, without changing the model's structure (the
        layer indices, and so the names in :meth:`state_dict`, stay the same).
        It has no parameters and no computation runs for it.

        Example::

            model = mojolearn.Sequential().linear(16).relu().identity().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("identity", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def leaky_relu(self, negative_slope=0.01):
        """Append a leaky ReLU activation (PyTorch's ``nn.LeakyReLU``):
        ``x`` where ``x >= 0``, else ``negative_slope * x``.

        Parameters
        ----------
        negative_slope : float, default 0.01
            The slope for negative inputs.

        Example::

            model = mojolearn.Sequential().linear(16).leaky_relu(0.1).linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("leaky_relu", (negative_slope,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def elu(self, alpha=1.0):
        """Append an ELU activation (PyTorch's ``nn.ELU``): ``x`` where
        ``x >= 0``, else ``alpha * (exp(x) - 1)``.

        Parameters
        ----------
        alpha : float, default 1.0
            The value the output approaches for large negative inputs is
            ``-alpha``.

        Example::

            model = mojolearn.Sequential().linear(16).elu().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("elu", (alpha,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def prelu(self, num_parameters=1, init=0.25):
        """Append a PReLU activation with a learned slope (PyTorch's
        ``nn.PReLU``): ``x`` where ``x >= 0``, else ``weight * x``.

        Parameters
        ----------
        num_parameters : int, default 1
            1 shares one slope across every element. Otherwise it must equal
            the size of the first axis of each sample (the channels of
            ``(channels, ...)`` samples, the features of ``(features,)``
            samples), and each channel learns its own slope.
        init : float, default 0.25
            The initial value of every slope; it must be greater than -1.

        The slopes are a parameter tensor ``weight`` of shape
        ``(num_parameters,)`` in :attr:`params_` and :meth:`state_dict`, and
        are trained with the other parameters.

        Example::

            model = mojolearn.Sequential(input_shape=(4, 16)).conv1d(8, 3, padding=1).prelu(8)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("prelu", (num_parameters, init), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def mish(self):
        """Append a Mish activation (PyTorch's ``nn.Mish``):
        ``x * tanh(softplus(x))``.

        Example::

            model = mojolearn.Sequential().linear(16).mish().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("mish", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def hardswish(self):
        """Append a hard swish activation (PyTorch's ``nn.Hardswish``):
        ``x * relu6(x + 3) / 6``, that is 0 for ``x <= -3``, ``x`` for
        ``x >= 3`` and ``x * (x + 3) / 6`` between.

        Example::

            model = mojolearn.Sequential().linear(16).hardswish().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("hardswish", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def hardsigmoid(self):
        """Append a hard sigmoid activation (PyTorch's ``nn.Hardsigmoid``):
        ``relu6(x + 3) / 6``, that is 0 for ``x <= -3``, 1 for ``x >= 3`` and
        ``x / 6 + 1 / 2`` between.

        Example::

            model = mojolearn.Sequential().linear(16).hardsigmoid().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("hardsigmoid", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # nn-activations end

    # nn-extra begin
    def relu6(self):
        """Append a ReLU6 activation (PyTorch's ``nn.ReLU6``):
        ``min(max(0, x), 6)``.

        Example::

            model = mojolearn.Sequential().linear(16).relu6().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("relu6", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def hardtanh(self, min_val=-1.0, max_val=1.0):
        """Append a hard tanh activation (PyTorch's ``nn.Hardtanh``): ``x``
        clamped to ``[min_val, max_val]``.

        Parameters
        ----------
        min_val : float, default -1.0
            The lowest output.
        max_val : float, default 1.0
            The highest output; it must be greater than ``min_val``.

        Example::

            model = mojolearn.Sequential().linear(16).hardtanh(-2.0, 2.0).linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("hardtanh", (min_val, max_val), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def selu(self):
        """Append a SELU activation (PyTorch's ``nn.SELU``):
        ``scale * x`` where ``x > 0``, else ``scale * alpha * (exp(x) - 1)``,
        with ``alpha = 1.6732632`` and ``scale = 1.0507010``.

        Example::

            model = mojolearn.Sequential().linear(16).selu().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("selu", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def celu(self, alpha=1.0):
        """Append a CELU activation (PyTorch's ``nn.CELU``): ``x`` where
        ``x >= 0``, else ``alpha * (exp(x / alpha) - 1)``.

        Parameters
        ----------
        alpha : float, default 1.0
            The scale of the negative side; it must not be 0.

        Example::

            model = mojolearn.Sequential().linear(16).celu(0.5).linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("celu", (alpha,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def softsign(self):
        """Append a softsign activation (PyTorch's ``nn.Softsign``):
        ``x / (1 + |x|)``.

        Example::

            model = mojolearn.Sequential().linear(16).softsign().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("softsign", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def tanhshrink(self):
        """Append a tanh shrink activation (PyTorch's ``nn.Tanhshrink``):
        ``x - tanh(x)``.

        Example::

            model = mojolearn.Sequential().linear(16).tanhshrink().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("tanhshrink", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def logsigmoid(self):
        """Append a log-sigmoid activation (PyTorch's ``nn.LogSigmoid``):
        ``log(1 / (1 + exp(-x)))``, computed stably for large ``|x|``.

        Example::

            model = mojolearn.Sequential().linear(16).logsigmoid().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("logsigmoid", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def hardshrink(self, lambd=0.5):
        """Append a hard shrink activation (PyTorch's ``nn.Hardshrink``):
        ``x`` where ``|x| > lambd``, else 0.

        Parameters
        ----------
        lambd : float, default 0.5
            The half-width of the interval set to 0.

        Example::

            model = mojolearn.Sequential().linear(16).hardshrink(0.1).linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("hardshrink", (lambd,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def softshrink(self, lambd=0.5):
        """Append a soft shrink activation (PyTorch's ``nn.Softshrink``):
        ``x - lambd`` where ``x > lambd``, ``x + lambd`` where
        ``x < -lambd``, else 0.

        Parameters
        ----------
        lambd : float, default 0.5
            The shrinkage; 0 or greater.

        Example::

            model = mojolearn.Sequential().linear(16).softshrink(0.1).linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("softshrink", (lambd,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def threshold(self, threshold, value):
        """Append a threshold activation (PyTorch's ``nn.Threshold``): ``x``
        where ``x > threshold``, else ``value``.

        Parameters
        ----------
        threshold : float
            Inputs above it pass unchanged.
        value : float
            The output for every other input.

        Example::

            model = mojolearn.Sequential().linear(16).threshold(0.1, 0.0).linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("threshold", (threshold, value), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def softmin(self, dim=-1):
        """Append a softmin (PyTorch's ``nn.Softmin``): the softmax of
        ``-x`` along one axis, so the smallest input takes the largest
        probability.

        Parameters
        ----------
        dim : int, default -1
            The axis, counted with the batch axis as PyTorch counts it: 1
            is the first axis of a sample, -1 the last. The batch axis (0)
            is refused.

        Example::

            model = mojolearn.Sequential().linear(4).softmin()
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("softmin", (dim,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def glu(self, dim=-1):
        """Append a gated linear unit (PyTorch's ``nn.GLU``): the input is
        split in two halves ``a`` and ``b`` along one axis and the output is
        ``a * sigmoid(b)``, half as long on that axis.

        Parameters
        ----------
        dim : int, default -1
            The axis that is split, counted with the batch axis as PyTorch
            counts it; its length must be even.

        Example: a gated layer with 16 outputs::

            model = mojolearn.Sequential().linear(32).glu().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("glu", (dim,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # nn-extra end

    def rms_norm(self, eps=1e-6):
        """Append a root-mean-square normalization of the last axis with a
        learned weight: ``x / sqrt(mean(x ** 2) + eps) * weight``.

        Example::

            model.rms_norm(1e-6)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("rms_norm", (eps,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def rotary(self, head_dim, theta=10000.0):
        """Append rotary position embeddings over ``(length, features)``
        samples: each block of ``head_dim`` features is rotated by angles of
        its position ``0 .. length - 1`` (the two halves of the block form
        the pairs). ``head_dim`` is even and divides the features.

        Example::

            model.linear(64).rotary(16)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("rotary", (head_dim, theta), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def multiply(self, source=-1):
        """Multiply the current output elementwise by the output of layer
        ``source`` (-1: the model input); the shapes must agree.

        Example: a sigmoid gate on the output of layer 0::

            model.linear(32).linear(32).sigmoid().multiply(0)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("multiply", (source,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def narrow(self, axis, start, length):
        """Keep positions ``start .. start + length - 1`` of sample axis
        ``axis`` (axes count from 0 within a sample).

        Example: a causal depthwise convolution over a ``(channels, length)``
        sample of length ``L``::

            model.conv1d(64, 4, padding=3, groups=64).narrow(1, 0, L)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("narrow", (axis, start, length), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def embedding(self, num_embeddings, embedding_dim):
        """Append an embedding lookup: each sample holds integer ids (stored
        as floats) in ``[0, num_embeddings)`` and each id becomes the
        ``embedding_dim`` values of its row in a learned table, so a
        ``(length,)`` sample becomes ``(length, embedding_dim)``.

        Example: token ids of 32 positions into 64 features::

            mojolearn.Sequential(input_shape=(32,)).embedding(512, 64)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("embedding", (num_embeddings, embedding_dim), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def attention(self, heads, kv_heads=None, rotary=True, theta=10000.0, window=0, causal=True):
        """Append multi-head self-attention over ``(length, features)``
        samples: query, key, value and output projections (no bias), scaled
        dot-product attention per head, with rotary position embeddings when
        ``rotary`` is True.

        Parameters
        ----------
        heads : int
            Number of query heads; it divides the features.
        kv_heads : int or None, default None
            Number of key and value heads (grouped-query attention); it
            divides ``heads``. None uses ``heads``.
        rotary : bool, default True
            Rotate queries and keys by their positions.
        theta : float, default 10000.0
            Rotary base.
        window : int, default 0
            With ``window > 0`` each position attends only to the ``window``
            most recent positions, itself included (sliding-window
            attention).
        causal : bool, default True
            Each position attends only to itself and earlier positions.

        Example: a pre-norm Transformer layer::

            S = mojolearn.Sequential
            mlp = S().rms_norm().gated(S().linear(256, bias=False).silu(),
                                       S().linear(256, bias=False)).linear(64, bias=False)
            model = (S(input_shape=(32,)).embedding(512, 64)
                     .residual_block(S().rms_norm().attention(4))
                     .residual_block(mlp))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("attention", (heads, kv_heads, rotary, theta, window, causal), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def lstm(self, hidden_size, num_layers=1, *, bidirectional=False, dropout=0.0, output="sequence", proj_size=0):
        """Append an LSTM over ``(length, features)`` samples from a zero
        state, as PyTorch's ``nn.LSTM``: the same weight layout, gate order
        and initialization (every tensor uniform in
        ``[-1/sqrt(hidden_size), 1/sqrt(hidden_size)]``).

        Parameters
        ----------
        hidden_size : int
            Size of the hidden state.
        num_layers : int, default 1
            Number of stacked layers; layer ``k + 1`` reads layer ``k``'s
            output sequence.
        bidirectional : bool, default False
            Add a reverse direction to every layer. It reads each sample's
            steps in reverse order, starting at its last valid step when
            ``lengths`` are given, and its states are concatenated after the
            forward direction's on the features.
        dropout : float, default 0.0
            Dropout probability on the output of every layer except the last,
            during :meth:`fit` only (no effect with one layer).
        output : {'sequence', 'final'}, default 'sequence'
            ``'sequence'``: every step's state of the last layer,
            ``(length, directions * hidden_size)`` (PyTorch's ``output``).
            ``'final'``: the last layer's final state of each direction,
            ``(directions, hidden_size)`` (PyTorch's ``h_n`` of the last
            layer).
        proj_size : int, default 0
            A positive value below ``hidden_size`` projects the hidden state
            before the next step. The output has ``proj_size`` features per
            direction and the cell state keeps ``hidden_size`` features.

        With ``lengths`` given to :meth:`fit` and :meth:`predict`, a sample's
        steps past its length do not change its state; the ``'sequence'``
        output there repeats the forward direction's final state and is 0
        for the reverse direction.

        With more than one layer, ``bidirectional=True`` or
        ``output='final'``, the module is written into the model as several
        layers (one recurrent layer per layer and direction, the joins of the
        directions and the dropout layers), in PyTorch's parameter order:
        ``weight_ih``, ``weight_hh``, ``bias_ih``, ``bias_hh`` of layer 0's
        forward direction, then of its reverse direction, then layer 1.
        Each projected layer adds ``weight_hr`` directly after its biases.

        Example: classify variable-length sequences of 3 features padded to
        20 steps by the final states of a two-layer bidirectional LSTM::

            model = (mojolearn.Sequential(input_shape=(20, 3))
                     .lstm(32, num_layers=2, bidirectional=True, output="final")
                     .flatten().linear(2)
                     .compile(loss="cross_entropy"))
            model.fit(X, y, lengths=lengths)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("lstm", (hidden_size, num_layers, bidirectional, dropout, output, proj_size), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def gru(self, hidden_size, num_layers=1, *, bidirectional=False, dropout=0.0, output="sequence"):
        """Append a GRU over ``(length, features)`` samples from a zero
        state, as PyTorch's ``nn.GRU``: the same weight layout, gate order
        and initialization. The arguments, ``lengths`` and the output are as
        for :meth:`lstm`.

        Example::

            mojolearn.Sequential(input_shape=(20, 3)).gru(32, output="final").flatten().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("gru", (hidden_size, num_layers, bidirectional, dropout, output), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def rnn(self, hidden_size, num_layers=1, *, bidirectional=False, dropout=0.0, output="sequence"):
        """Append a tanh recurrent layer over ``(length, features)`` samples
        from a zero state, as PyTorch's ``nn.RNN`` with
        ``nonlinearity='tanh'``. The arguments, ``lengths`` and the output
        are as for :meth:`lstm`.

        Example::

            mojolearn.Sequential(input_shape=(20, 3)).rnn(32).narrow(0, 19, 1).flatten().linear(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("rnn", (hidden_size, num_layers, bidirectional, dropout, output), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def batch_norm1d(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        """Append batch normalization over the channels of ``(channels,)`` or
        ``(channels, length)`` samples, as PyTorch's ``nn.BatchNorm1d``.

        During :meth:`fit` each channel is normalized with the mean and
        (biased) variance of the batch over its rows and positions, and the
        running statistics are updated as
        ``running = (1 - momentum) * running + momentum * batch`` (the
        variance unbiased). :meth:`predict` and validation normalize with the
        running statistics. Then a learned per-channel ``weight`` (initially
        1) and ``bias`` (initially 0) are applied. The running statistics are
        saved with the model (``params_``, :meth:`state_dict`, checkpoints)
        and are never changed by the optimizer.

        Parameters
        ----------
        num_features : int
            The number of channels, the first axis of each sample.
        eps : float, default 1e-5
            Added to the variance before its square root.
        momentum : float, default 0.1
            Weight of the batch statistics in the running update, in [0, 1];
            ``None`` (a cumulative average) is refused.
        affine, track_running_stats : bool, default True
            PyTorch's options; only ``True`` is supported (a learned scale
            and shift, and running statistics for :meth:`predict`).

        Example::

            model = (mojolearn.Sequential(input_shape=(3, 64))
                     .conv1d(16, 5, padding=2).batch_norm1d(16).relu()
                     .adaptive_avg_pool1d(1).flatten().linear(2))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("batch_norm1d", (num_features, eps, momentum, affine, track_running_stats), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def batch_norm2d(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        """Append batch normalization over the channels of
        ``(channels, height, width)`` samples, as PyTorch's
        ``nn.BatchNorm2d``: :meth:`batch_norm1d` with the statistics taken
        over the rows and both spatial axes (the same parameters).

        Example::

            model = (mojolearn.Sequential(input_shape=(1, 28, 28))
                     .conv2d(8, 3, padding=1).batch_norm2d(8).relu()
                     .flatten().linear(10))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("batch_norm2d", (num_features, eps, momentum, affine, track_running_stats), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    # nn-norms begin
    def group_norm(self, num_groups, num_channels, eps=1e-5, affine=True):
        """Append group normalization, as PyTorch's ``nn.GroupNorm``.

        The channels of each sample (its first axis) are split into
        ``num_groups`` groups of consecutive channels. Every group of every
        sample is normalized with its own mean and (biased) variance over
        its channels and the remaining axes, so the result does not depend
        on the other rows of the batch and is the same in :meth:`fit` and
        :meth:`predict`. With ``affine`` a learned per-channel ``weight``
        (initially 1) and ``bias`` (initially 0) are then applied.

        Parameters
        ----------
        num_groups : int
            The number of groups; it must divide ``num_channels``.
            ``num_groups=1`` normalizes every sample as a whole (layer norm
            over all its values); ``num_groups=num_channels`` normalizes each
            channel separately (instance norm).
        num_channels : int
            The number of channels, the first axis of each sample.
        eps : float, default 1e-5
            Added to the variance before its square root.
        affine : bool, default True
            Whether to learn the per-channel ``weight`` and ``bias``.

        Example::

            model = (mojolearn.Sequential(input_shape=(3, 64))
                     .conv1d(16, 5, padding=2).group_norm(4, 16).relu()
                     .adaptive_avg_pool1d(1).flatten().linear(2))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("group_norm", (num_groups, num_channels, eps, affine), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def instance_norm1d(self, num_features, eps=1e-5, momentum=0.1, affine=False, track_running_stats=False):
        """Append instance normalization over ``(channels, length)``
        samples, as PyTorch's ``nn.InstanceNorm1d``.

        Each channel of each sample is normalized with its own mean and
        (biased) variance over the length. With ``affine`` a learned
        per-channel ``weight`` (initially 1) and ``bias`` (initially 0) are
        then applied.

        With ``track_running_stats`` the layer also keeps running statistics
        per channel: during :meth:`fit` they are updated as
        ``running = (1 - momentum) * running + momentum * stat``, with
        ``stat`` the batch's average of the per-sample means and (unbiased)
        variances, and :meth:`predict` and validation normalize with them.
        Without it every call normalizes with the sample's own statistics.
        The running statistics are saved with the model (``params_``,
        :meth:`state_dict`, checkpoints) and are never changed by the
        optimizer.

        Parameters
        ----------
        num_features : int
            The number of channels, the first axis of each sample.
        eps : float, default 1e-5
            Added to the variance before its square root.
        momentum : float, default 0.1
            Weight of the batch statistics in the running update, in [0, 1].
        affine : bool, default False
            Whether to learn the per-channel ``weight`` and ``bias``.
        track_running_stats : bool, default False
            Whether to keep running statistics and use them in
            :meth:`predict`.

        Example::

            model = (mojolearn.Sequential(input_shape=(3, 64))
                     .conv1d(16, 5, padding=2).instance_norm1d(16, affine=True)
                     .relu().adaptive_avg_pool1d(1).flatten().linear(2))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("instance_norm1d", (num_features, eps, momentum, affine, track_running_stats), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def instance_norm2d(self, num_features, eps=1e-5, momentum=0.1, affine=False, track_running_stats=False):
        """Append instance normalization over ``(channels, height, width)``
        samples, as PyTorch's ``nn.InstanceNorm2d``: :meth:`instance_norm1d`
        with the statistics taken over both spatial axes.

        Example::

            model = (mojolearn.Sequential(input_shape=(1, 28, 28))
                     .conv2d(8, 3, padding=1).instance_norm2d(8, affine=True)
                     .relu().flatten().linear(10))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("instance_norm2d", (num_features, eps, momentum, affine, track_running_stats), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # nn-norms end

    # nn-3d-infer begin
    def flip(self, dims):
        """Append a layer that reverses each sample along ``dims``, as
        ``torch.flip``.

        ``dims`` count the batch axis, as PyTorch's do: ``1`` is the first
        axis of a sample (its channels for an image), ``-1`` the last. The
        batch axis ``0`` cannot be flipped. The gradient is the upstream
        gradient flipped back. Every value is moved, never changed, so the
        result is exact.

        Parameters
        ----------
        dims : int or tuple of int
            The axes to reverse; each at most once.

        Example::

            model = (mojolearn.Sequential(input_shape=(1, 8, 8))
                     .flip(-1).conv2d(4, 3, padding=1).relu()
                     .flatten().linear(2))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("flip", (dims,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # nn-3d-infer end

    # fft-3 begin
    def afno2d(self, hidden_size, num_blocks=8, sparsity_threshold=0.01, hard_thresholding_fraction=1,
               hidden_size_factor=1):
        """Append FourCastNet's adaptive Fourier neural operator block
        (``AFNO2D``) over ``(height, width, hidden_size)`` samples.

        The block mixes tokens in the frequency domain: a 2-D real FFT
        (``norm='ortho'``) over height and width, a block-diagonal complex
        two-layer MLP with ReLU on the kept modes, soft shrinkage, the
        inverse FFT, and the input added back. Its arguments and parameter
        shapes are FourCastNet's; the samples use FourCastNet's channels-last
        layout, so permute a ``(channels, height, width)`` image first.

        Parameters
        ----------
        hidden_size : int
            Channels of the input (its last axis).
        num_blocks : int, default 8
            Diagonal blocks of the MLP; divides ``hidden_size``.
        sparsity_threshold : float, default 0.01
            The soft shrinkage threshold (``lambd`` of ``softshrink``).
        hard_thresholding_fraction : float, default 1
            The fraction of frequency modes kept, between 0 and 1.
        hidden_size_factor : int, default 1
            Width of the MLP's hidden layer per block, as a multiple of the
            block size.

        The parameters are ``w1``, ``b1``, ``w2`` and ``b2`` in FourCastNet's
        shapes (a leading axis of 2 holds the real and imaginary parts).
        FourCastNet draws them from a normal distribution with standard
        deviation 0.02; here they are drawn uniformly with the same standard
        deviation. Computation is in float32.

        Example::

            model = (mojolearn.Sequential(input_shape=(8, 8, 16))
                     .afno2d(16, num_blocks=4)
                     .flatten().linear(1))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("afno2d", (hidden_size, num_blocks, sparsity_threshold,
                                                          hard_thresholding_fraction, hidden_size_factor),
                                               _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # fft-3 end

    def selective_scan(self, d_state=16):
        """Append Mamba's selective state-space scan over ``(length,
        features)`` samples whose features are ``[u | delta | B | C]``:
        ``dim`` input channels ``u``, their ``dim`` step sizes ``delta``
        (already positive, for example after ``softplus``), and the
        ``d_state`` input and output projections ``B`` and ``C`` of each
        position, so ``features = 2 * dim + 2 * d_state``. The output is
        ``(length, dim)``: ``y + u * D`` with ``y[t] = C[t] . h[t]`` and
        ``h[t] = exp(delta[t] * A) * h[t - 1] + delta[t] * B[t] * u[t]``
        from ``h = 0``, where ``A = -exp(A_log)``. ``A_log``
        ``(dim, d_state)`` and ``D`` ``(dim,)`` are learned, initialized as
        in Mamba (``A_log[:, n] = log(n + 1)``, ``D = 1``).

        Parameters
        ----------
        d_state : int, default 16
            State size per channel: 4, 8 or 16.

        Example: the core of a Mamba mixer over ``(length, 64)`` samples::

            # u, delta, b, c: indices of the layers giving the four parts
            model.concat([u, delta, b, c], axis=1).selective_scan(16)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("selective_scan", (d_state,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def ssd_scan(self, heads):
        """Append Mamba-2's state-space dual scan over ``(length,
        features)`` samples whose features are ``[x | B | C | dt]``:
        ``heads`` groups of 64 input channels ``x``, the 128 input and
        128 output projections ``B`` and ``C`` of each position (one group
        shared by every head), and one step size ``dt`` per head (already
        positive, for example after ``softplus``), so ``features = 65 *
        heads + 256``. The output is ``(length, 64 * heads)``: per head
        ``y[t] = C[t] . h[t] + D * x[t]`` with ``h[t] = exp(dt[t] * A) *
        h[t - 1] + dt[t] * B[t] x[t]`` from ``h = 0``, where ``A =
        -exp(A_log)``, computed by Mamba-2's chunked algorithm.
        ``A_log`` and ``D`` (one value per head) are learned, initialized
        to ``A_log = log(1), .., log(heads)`` and ``D = 1``.

        Parameters
        ----------
        heads : int
            Number of heads of 64 channels.

        Example: the core of a two-head Mamba-2 mixer over ``(length,
        386)`` samples::

            model.ssd_scan(2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("ssd_scan", (heads,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def trapezoid_scan(self, heads, d_state):
        """Append Mamba-3's trapezoid state-space scan over ``(length,
        features)`` samples whose features are ``[v | k | q | dt | A |
        trap]``: per head, ``headdim`` values ``v``, ``d_state`` keys ``k``
        and queries ``q``, and one step size ``dt``, decay rate ``A`` and
        trapezoid logit ``trap`` per position, so ``features = heads *
        (headdim + 2 * d_state + 3)``. The output is ``(length, heads *
        headdim)``. Per head, from ``h = 0``::

            alpha = exp(A dt), sigma = sigmoid(trap)
            h[t] = alpha h[t-1] + dt (1 - sigma) alpha k[t-1] v[t-1]
                   + dt sigma k[t] v[t]
            y[t] = q[t] . h[t] + D v[t]

        ``D`` ``(heads,)`` is learned, initialized to 1.

        Parameters
        ----------
        heads : int
            Number of heads.
        d_state : int
            State size per head.

        Example: the core of a Mamba-3 mixer with 2 heads of 16 channels
        and 32 states over ``(length, 2 * (16 + 64 + 3))`` samples::

            model.trapezoid_scan(heads=2, d_state=32)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("trapezoid_scan", (heads, d_state), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def lm_head(self, vocab=None, tie=None):
        """Append a language-model head: the ``vocab`` logits of every
        position, ``h @ weight.T`` with a learned ``weight`` of shape
        ``(vocab, features)`` (no bias), so a ``(length, features)`` sample
        becomes ``(length, vocab)``. Train it with
        ``compile(loss="token_cross_entropy")`` and ``y`` the
        ``(n_samples, length)`` int32 next-token ids: the loss is the mean
        cross-entropy over every token, computed without forming the
        logits. As the last layer, ``predict`` returns every position's
        logits, ``(n_samples, length * vocab)`` in row-major order.

        Parameters
        ----------
        vocab : int, optional
            Vocabulary size (at least 2). Required unless ``tie`` is given.
        tie : int, optional
            Index of an earlier ``embedding`` layer whose table the head
            uses as its weight (weight tying, as in GPT-2 and Llama's
            ``tie_word_embeddings``). The head then has no parameter of its
            own; the table's gradient is the sum of its two uses. The
            embedding must be ``(vocab, features)``.

        Example: a small causal language model over token ids, the head
        tied to the embedding::

            model = (mojolearn.Sequential().embedding(256, 64)
                     .attention(4).lm_head(tie=0)
                     .compile(loss="token_cross_entropy", optimizer="adamw"))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("lm_head", (vocab, tie), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    # p090n-blocks begin (autograd/nn_block_kinds.mojo)
    def mamba1_block(self):
        """Append a Mamba-1 block over ``(length, d_model)`` samples: the
        block of :class:`mojolearn.Mamba1Block` (RMSNorm, the selective
        state-space mixer and the residual), trained with the model.

        The block's sizes follow ``d_model`` (the input's last axis): inner
        width ``2 * d_model``, state size 16, convolution width 4, dt rank
        ``ceil(d_model / 16)``. The parameters carry the block's names and
        shapes (``norm.weight``, ``in_proj.weight``, ``conv1d.weight``,
        ``conv1d.bias``, ``x_proj.weight``, ``dt_proj.weight``,
        ``dt_proj.bias``, ``A_log``, ``D``, ``out_proj.weight``), so
        ``load_state_dict`` takes a ``Mamba1Block``'s weights. They start as
        mamba_ssm initializes them: norm and ``D`` at 1, ``A_log`` at
        ``log(1..16)``, projections uniform in ``[-1/sqrt(fan_in), 1/sqrt(fan_in)]``; the dt
        bias starts at the inverse softplus of 0.01 for every channel.

        Example::

            model = (mojolearn.Sequential(input_shape=(32, 64))
                     .mamba1_block().flatten().linear(1))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("mamba1_block", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def mamba2_block(self, dt_limit=(0.0, float("inf"))):
        """Append a Mamba-2 block over ``(length, d_model)`` samples: the
        block of :class:`mojolearn.Mamba2Block` (RMSNorm, the SSD mixer with
        its gated norm, and the residual), trained with the model.

        ``d_model`` (the input's last axis) must be a multiple of 32; the
        block's other sizes are fixed (state 128, head dimension 64, chunk
        256, expand 2). The parameters carry the block's names and shapes
        (``block_norm.weight``, ``in_proj.weight``, ``conv1d.weight``,
        ``conv1d.bias``, ``dt_bias``, ``A_log``, ``D``, ``norm.weight``,
        ``out_proj.weight``). At the start the norms and ``D`` are 1,
        ``A_log`` is ``log(1..H)`` over the heads, ``dt_bias`` is
        the inverse softplus of 0.01, and projections and the convolution are
        uniform in ``[-1/sqrt(fan_in), 1/sqrt(fan_in)]``.

        Parameters
        ----------
        dt_limit : tuple of float, default (0.0, inf)
            Clamp ``(lo, hi)`` applied to dt.

        Example::

            model = (mojolearn.Sequential(input_shape=(16, 64))
                     .mamba2_block().flatten().linear(1))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("mamba2_block", (dt_limit,), _SEQUENTIAL_NO_KEYWORDS),
                                 _SEQUENTIAL_CONTEXT)

    def mamba3_block(self):
        """Append a Mamba-3 (SISO) block over ``(length, d_model)`` samples:
        the block of :class:`mojolearn.Mamba3Block` (RMSNorm, the
        trapezoidal mixer and the residual), trained with the model.

        ``d_model`` (the input's last axis) must be a multiple of 32; the
        block's other sizes are fixed (state 128, head dimension 64, chunk
        64, expand 2). The parameters carry the block's names and shapes
        (``block_norm.weight``, ``in_proj.weight``, ``dt_bias``,
        ``B_norm.weight``, ``C_norm.weight``, ``B_bias``, ``C_bias``, ``D``,
        ``out_proj.weight``). At the start the norms and ``D`` are 1, the B
        and C biases 0, ``dt_bias`` the inverse softplus of 0.01, and the
        projections uniform in ``[-1/sqrt(fan_in), 1/sqrt(fan_in)]``.

        Example::

            model = (mojolearn.Sequential(input_shape=(16, 64))
                     .mamba3_block().flatten().linear(1))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("mamba3_block", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def transformer_block(self, n_heads, intermediate_size, n_kv_heads=None, window=0, rope_theta=10000.0,
                          rope_dim=None, rope_scaling=None, qkv_bias=False, o_bias=False, norm="rmsnorm",
                          norm_eps=1e-6, norm_bias=False, mlp="swiglu", mlp_bias=False, qk_norm=False,
                          attn_softcap=None):
        """Append a transformer decoder block over ``(length, d_model)``
        samples: the block of :class:`mojolearn.TransformerBlock` (input
        norm, causal self-attention with rotary position embeddings and
        grouped-query attention, residual, norm, MLP, residual), trained
        with the model.

        Parameters
        ----------
        n_heads : int
            Attention heads; ``d_model`` (the input's last axis) must be a
            multiple of it. The head dimension is ``d_model // n_heads``.
        intermediate_size : int
            Width of the MLP.
        n_kv_heads : int or None, default None
            Key/value heads; None means ``n_heads``.
        window : int, default 0
            Sliding-window length; 0 attends to every earlier position.
        rope_theta, rope_dim, qkv_bias, o_bias, norm, norm_eps, norm_bias, mlp, mlp_bias, qk_norm
            As in :class:`mojolearn.TransformerBlock`, with the same
            defaults.
        rope_scaling, attn_softcap : None
            Taken by :class:`mojolearn.TransformerBlock` only; any other
            value is refused.

        The parameters carry the block's names and shapes in the
        ``(out, in)`` layout (``input_layernorm.weight``,
        ``post_attention_layernorm.weight``, ``q_proj.weight``,
        ``k_proj.weight``, ``v_proj.weight``, ``o_proj.weight``,
        ``gate_proj.weight``, ``up_proj.weight``, ``down_proj.weight``, and
        the biases and norms the options add). Norm weights start at 1
        (0 for ``norm='rmsnorm_offset'``), norm biases at 0, projections and
        their biases uniform in ``[-1/sqrt(fan_in), 1/sqrt(fan_in)]``.

        Example: Mamba-3 and attention blocks in one language model::

            model = (mojolearn.Sequential(input_shape=(32,))
                     .embedding(256, 64).mamba3_block()
                     .transformer_block(4, 128).rms_norm().lm_head(tie=0)
                     .compile(loss="token_cross_entropy", optimizer="adamw"))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("transformer_block",
                                               (n_heads, intermediate_size, n_kv_heads, window, rope_theta,
                                                rope_dim, rope_scaling, qkv_bias, o_bias, norm, norm_eps,
                                                norm_bias, mlp, mlp_bias, qk_norm, attn_softcap),
                                               _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # p090n-blocks end

    # p090n-kinds2 begin (autograd/nn_moe.mojo)
    def moe(self, intermediate_size, num_experts=8, top_k=2, norm_topk_prob=True, hidden_act="silu"):
        """Append a sparse mixture-of-experts block: the block of
        :class:`mojolearn.MoEBlock` (Mixtral's ``MixtralSparseMoeBlock``),
        trained with the model.

        A router scores every position against ``num_experts`` experts; the
        ``top_k`` highest softmax probabilities are kept (renormalized to sum
        to one when ``norm_topk_prob``), each chosen expert computes
        ``down_proj(silu(gate) * up)``, and the output is the weighted sum.
        Routing ties go to the lower expert index. The input's last axis is
        the model dimension (MoEBlock's ``hidden_size``); every other axis
        indexes positions, and the output has the input's shape.

        Parameters
        ----------
        intermediate_size : int
            Expert hidden dimension.
        num_experts : int, default 8
            Number of experts.
        top_k : int, default 2
            Experts per position, between 1 and ``num_experts``.
        norm_topk_prob : bool, default True
            Renormalize the kept routing probabilities.
        hidden_act : str, default 'silu'
            Expert activation; only ``'silu'`` is supported.

        The parameters carry MoEBlock's names and shapes: ``router``
        ``(num_experts, hidden_size)``, ``gate_up_proj``
        ``(num_experts, 2 * intermediate_size, hidden_size)`` and
        ``down_proj`` ``(num_experts, hidden_size, intermediate_size)``, so
        ``load_state_dict`` takes a ``MoEBlock``'s weights. They start
        uniform in ``[-1/sqrt(fan_in), 1/sqrt(fan_in)]`` (``hidden_size``
        for the router and ``gate_up_proj``, ``intermediate_size`` for
        ``down_proj``).

        Example::

            model = (mojolearn.Sequential(input_shape=(16, 32))
                     .moe(64, num_experts=4, top_k=2).flatten().linear(1))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("moe", (intermediate_size, num_experts, top_k, norm_topk_prob,
                                                       hidden_act), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # p090n-kinds2 end

    # nf-leftovers-2 begin: the graph convolutions and the spectral convolution of mojolearn.neuralops as layers
    def gcn_conv(self, out_channels, *, improved=False, add_self_loops=True, normalize=True, bias=True):
        """Append a graph convolution (Kipf and Welling), as PyTorch Geometric's ``GCNConv``.

        The layer's sample is ``(nodes, channels)`` and one graph is one
        batch: give the model ``X`` of shape ``(1, nodes, channels)`` and
        pass the graph to :meth:`fit` and :meth:`predict` as ``graph=``
        (an edge index of shape ``(2, edges)``, or ``(edge_index,
        edge_weight)``). The output is ``(nodes, out_channels)``.

        Parameters
        ----------
        out_channels : int
            Output features per node.
        improved : bool, default False
            Self loops weigh 2 instead of 1.
        add_self_loops : bool, default True
            Add a self loop to every node without one (when normalizing).
        normalize : bool, default True
            Use the symmetric normalization ``D^-1/2 (A + I) D^-1/2``.
        bias : bool, default True
            Add a learnable bias.

        The parameters carry ``GCNConv``'s names: ``lin.weight``
        ``(out_channels, in_channels)`` and ``bias``, so
        ``load_state_dict`` takes a ``GCNConv``'s weights.

        Example::

            model = mojolearn.Sequential(input_shape=(34, 8)).gcn_conv(16).relu().gcn_conv(4)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("gcn_conv", (out_channels, improved, add_self_loops, normalize, bias),
                                               _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def sage_conv(self, out_channels, *, bias=True):
        """Append a GraphSAGE convolution with mean aggregation, as PyTorch Geometric's ``SAGEConv``.

        Each node's output is ``lin_l(mean of its neighbours) + lin_r(x)``.
        Samples and ``graph=`` as in :meth:`gcn_conv`.

        Parameters
        ----------
        out_channels : int
            Output features per node.
        bias : bool, default True
            Add a learnable bias (to ``lin_l``).

        The parameters carry ``SAGEConv``'s names: ``lin_l.weight``,
        ``lin_l.bias`` and ``lin_r.weight``.

        Example::

            model = mojolearn.Sequential(input_shape=(34, 8)).sage_conv(16).relu().sage_conv(4)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("sage_conv", (out_channels, bias), _SEQUENTIAL_NO_KEYWORDS),
                                 _SEQUENTIAL_CONTEXT)

    def gat_conv(self, out_channels, *, heads=1, concat=True, negative_slope=0.2, add_self_loops=True, bias=True):
        """Append a graph attention layer (Velickovic et al.), as PyTorch Geometric's ``GATConv``.

        Samples and ``graph=`` as in :meth:`gcn_conv`. The output is
        ``(nodes, heads * out_channels)`` with ``concat``, else the mean of
        the heads, ``(nodes, out_channels)``.

        Parameters
        ----------
        out_channels : int
            Output features per node and head.
        heads : int, default 1
            Attention heads.
        concat : bool, default True
            Concatenate the heads (else average them).
        negative_slope : float, default 0.2
            Slope of the leaky ReLU on the attention scores.
        add_self_loops : bool, default True
            Replace the graph's self loops with one per node.
        bias : bool, default True
            Add a learnable bias.

        The parameters carry ``GATConv``'s names: ``lin.weight``,
        ``att_src``, ``att_dst`` (each ``(1, heads, out_channels)``) and
        ``bias``. There is no attention dropout.

        Example::

            model = mojolearn.Sequential(input_shape=(34, 8)).gat_conv(8, heads=4).elu().gat_conv(4)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("gat_conv", (out_channels, heads, concat, negative_slope,
                                                            add_self_loops, bias), _SEQUENTIAL_NO_KEYWORDS),
                                 _SEQUENTIAL_CONTEXT)

    def gin_conv(self, hidden_channels, out_channels, *, eps=0.0):
        """Append a graph isomorphism layer (Xu et al.), as PyTorch Geometric's ``GINConv``.

        Each node's output is ``nn((1 + eps) x + sum of its neighbours)``
        with ``nn`` = Linear, ReLU, Linear. Samples and ``graph=`` as in
        :meth:`gcn_conv`.

        Parameters
        ----------
        hidden_channels : int
            Width of the inner Linear.
        out_channels : int
            Output features per node.
        eps : float, default 0.0
            The fixed ``eps``.

        The parameters carry ``GINConv``'s names for that ``nn``:
        ``nn.0.weight``, ``nn.0.bias``, ``nn.2.weight``, ``nn.2.bias``.

        Example::

            model = mojolearn.Sequential(input_shape=(34, 8)).gin_conv(32, 16).relu().gin_conv(32, 4)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("gin_conv", (hidden_channels, out_channels, eps),
                                               _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def spectral_conv1d(self, out_channels, modes):
        """Append a 1-D spectral convolution, the Fourier layer of a Fourier neural operator.

        The sample is ``(in_channels, points)``; the layer keeps the lowest
        ``modes`` Fourier modes of each channel, mixes them with a learned
        complex ``(in_channels, out_channels, modes)`` weight and returns to
        ``(out_channels, points)``.

        Parameters
        ----------
        out_channels : int
            Output channels.
        modes : int
            Fourier modes kept, at most ``points // 2``.

        The parameter is ``weight`` of shape ``(in_channels, out_channels,
        modes, 2)`` (real and imaginary parts).

        Example::

            model = mojolearn.Sequential(input_shape=(2, 64)).spectral_conv1d(16, 12).gelu().spectral_conv1d(1, 12)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("spectral_conv1d", (out_channels, modes), _SEQUENTIAL_NO_KEYWORDS),
                                 _SEQUENTIAL_CONTEXT)
    # nf-leftovers-2 end

    def gated(self, gate, up):
        """Append a gated block: ``gate(h) * up(h)``, where ``h`` is the
        current output (a gated MLP: SwiGLU is ``gate`` a linear layer and
        :meth:`silu`, ``up`` a linear layer).

        Parameters
        ----------
        gate, up : Sequential
            The layers of the two paths; their outputs must have the same
            shape. Their layers are copied into this model; the two models
            themselves are not changed or trained.

        Examples
        --------
        >>> import mojolearn
        >>> gate = mojolearn.Sequential().linear(32, bias=False).silu()
        >>> up = mojolearn.Sequential().linear(32, bias=False)
        >>> model = mojolearn.Sequential(input_shape=(8, 16)).gated(gate, up).linear(16)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("gated", (gate, up), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    # nn-attention begin
    def multihead_attention(self, embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False,
                            add_zero_attn=False, kdim=None, vdim=None, batch_first=True, *, source=None,
                            is_causal=False, attn_mask=None, key_padding_mask=False):
        """Append multi-head attention, as PyTorch's ``nn.MultiheadAttention``
        with ``batch_first=True``, over ``(length, embed_dim)`` samples.

        The queries are the current output. The keys and values are the
        current output too (self-attention), or the output of layer
        ``source`` (cross-attention, for example a decoder attending to an
        encoder's output). Each projection is ``x W^T + b``; per head the
        result is ``softmax(q k^T / sqrt(head_dim) + mask) v``; the heads
        are joined and projected by ``out_proj``. The output has the shape
        of the queries.

        Parameters
        ----------
        embed_dim : int
            The features of the queries and of the output.
        num_heads : int
            Number of heads; it divides ``embed_dim``.
        dropout : float, default 0.0
            Dropout on the attention weights during :meth:`fit`.
        bias : bool, default True
            Add the projection biases ``in_proj_bias`` and ``out_proj.bias``.
            Without bias they stay zero and are never trained.
        add_bias_kv, add_zero_attn : bool, default False
            Must be False.
        kdim, vdim : int or None, default None
            The features of the keys and values (equal: both come from
            ``source``). None takes ``embed_dim``.
        batch_first : bool, default True
            Must be True: samples are ``(length, features)``.
        source : int or None, default None
            None for self-attention, -1 for the model input, or the index of
            an earlier layer whose output gives the keys and values.
        is_causal : bool, default False
            Each query attends only to keys at its own position or before.
        attn_mask : None or 'causal', default None
            ``'causal'`` is the same as ``is_causal=True``.
        key_padding_mask : bool, default False
            Ignore the keys at or past each sample's length, the
            ``lengths`` given to :meth:`fit` and :meth:`predict` (PyTorch's
            ``key_padding_mask`` True there). The keys must have the model
            input's length.

        The parameters are PyTorch's: ``in_proj_weight`` ``(3 * embed_dim,
        embed_dim)`` (the query, key and value weights stacked),
        ``out_proj.weight``, ``in_proj_bias`` and ``out_proj.bias``,
        initialized as PyTorch does. With a ``kdim`` other than
        ``embed_dim``, ``in_proj_weight`` is one vector: the query weight
        ``(embed_dim, embed_dim)`` then the key and value weights side by side
        ``(kdim, 2 * embed_dim)``, each laid out (inputs, outputs).

        Examples
        --------
        >>> import mojolearn
        >>> model = (mojolearn.Sequential(input_shape=(10,)).embedding(20, 16)
        ...          .positional_encoding(16, dropout=0.0)
        ...          .multihead_attention(16, 4, is_causal=True)
        ...          .flatten().linear(3))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("multihead_attention", (embed_dim, num_heads, dropout, bias, add_bias_kv, add_zero_attn, kdim, vdim, batch_first, source, is_causal, attn_mask, key_padding_mask), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def positional_encoding(self, d_model, dropout=0.1, max_len=5000):
        """Append the sinusoidal positional encoding of "Attention Is All You
        Need" (the ``PositionalEncoding`` of PyTorch's transformer
        tutorial): ``x + PE[:length]`` with ``PE[p, 2j] = sin(p / 10000^(2j /
        d_model))`` and ``PE[p, 2j + 1] = cos(p / 10000^(2j / d_model))``,
        then dropout during :meth:`fit`. It has no parameters.

        Parameters
        ----------
        d_model : int
            The features of each position (even).
        dropout : float, default 0.1
            Dropout after the addition.
        max_len : int, default 5000
            The longest sequence accepted (at most 8192).

        Examples
        --------
        >>> import mojolearn
        >>> model = mojolearn.Sequential(input_shape=(12,)).embedding(50, 32).positional_encoding(32)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("positional_encoding", (d_model, dropout, max_len), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def transformer_encoder_layer(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu",
                                  layer_norm_eps=1e-5, batch_first=True, norm_first=False, bias=True, *,
                                  is_causal=False, key_padding_mask=False):
        """Append a Transformer encoder layer, as PyTorch's
        ``nn.TransformerEncoderLayer`` with ``batch_first=True``.

        With ``norm_first=False``: ``x = norm1(x + dropout(self_attn(x)))``
        then ``x = norm2(x + dropout(ff(x)))``, where ``ff`` is ``linear(
        dim_feedforward)``, the activation, dropout and ``linear(d_model)``.
        With ``norm_first=True`` the norms come first:
        ``x = x + dropout(self_attn(norm1(x)))``, ``x = x + dropout(ff(norm2(
        x)))``. The layer is written into the model as its modules
        (:meth:`multihead_attention`, :meth:`dropout`, :meth:`residual`,
        :meth:`layer_norm`, :meth:`linear` and the activation), which appear
        in :attr:`layers` and in the parameter names.

        Parameters
        ----------
        d_model : int
            The features of each position.
        nhead : int
            Attention heads; it divides ``d_model``.
        dim_feedforward : int, default 2048
            The width of the feed-forward network.
        dropout : float, default 0.1
            Dropout in attention, after attention and in the feed-forward
            network, during :meth:`fit`.
        activation : {'relu', 'gelu'}, default 'relu'
        layer_norm_eps : float, default 1e-5
        batch_first : bool, default True
            Must be True.
        norm_first : bool, default False
        bias : bool, default True
            Must be True.
        is_causal : bool, default False
            A causal mask in self-attention.
        key_padding_mask : bool, default False
            Ignore the positions at or past each sample's ``lengths`` (see
            :meth:`multihead_attention`).

        Examples
        --------
        >>> import mojolearn
        >>> model = (mojolearn.Sequential(input_shape=(16,)).embedding(100, 32)
        ...          .positional_encoding(32)
        ...          .transformer_encoder_layer(32, 4, dim_feedforward=64)
        ...          .flatten().linear(2))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("transformer_encoder_layer", (d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps, batch_first, norm_first, bias, is_causal, key_padding_mask), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def transformer_decoder_layer(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu",
                                  layer_norm_eps=1e-5, batch_first=True, norm_first=False, bias=True, *,
                                  memory=None, tgt_is_causal=False, tgt_key_padding_mask=False,
                                  memory_key_padding_mask=False):
        """Append a Transformer decoder layer, as PyTorch's
        ``nn.TransformerDecoderLayer`` with ``batch_first=True``: self-attention
        over the current output, attention to ``memory`` (the output of an
        earlier layer, typically an encoder's), and the feed-forward network,
        each with dropout, a residual connection and a layer norm (first, with
        ``norm_first=True``). The layer is written into the model as its
        modules, as for :meth:`transformer_encoder_layer`.

        Parameters
        ----------
        d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps, batch_first, norm_first, bias
            As for :meth:`transformer_encoder_layer`.
        memory : int or None, default None
            The layer whose output is attended to (-1: the model input); it
            has ``d_model`` features. None only in a layer given to
            :meth:`transformer_decoder`, which sets it.
        tgt_is_causal : bool, default False
            A causal mask in self-attention (each position sees only itself
            and earlier ones), as a decoder trained with teacher forcing needs.
        tgt_key_padding_mask, memory_key_padding_mask : bool, default False
            Ignore the target or memory positions at or past each sample's
            ``lengths`` (see :meth:`multihead_attention`).

        Examples
        --------
        >>> import mojolearn
        >>> S = mojolearn.Sequential
        >>> enc = S(input_shape=(8, 16)).transformer_encoder_layer(16, 2, 32, dropout=0.0)
        >>> memory = len(enc.layers) - 1   # the encoder layer's last module
        >>> model = (enc.transformer_decoder_layer(16, 2, 32, dropout=0.0, memory=memory, tgt_is_causal=True)
        ...          .flatten().linear(4))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("transformer_decoder_layer", (d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps, batch_first, norm_first, bias, memory, tgt_is_causal, tgt_key_padding_mask, memory_key_padding_mask), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def transformer_encoder(self, encoder_layer, num_layers, norm=None):
        """Append ``num_layers`` copies of ``encoder_layer`` (a ``Sequential``
        holding a :meth:`transformer_encoder_layer`), then ``norm``, as
        PyTorch's ``nn.TransformerEncoder``. Each copy has its own
        parameters; ``encoder_layer`` itself is not changed or trained.

        Parameters
        ----------
        encoder_layer : Sequential
        num_layers : int
        norm : Sequential or None, default None
            Layers after the last copy, for example
            ``Sequential().layer_norm()``.

        Examples
        --------
        >>> import mojolearn
        >>> S = mojolearn.Sequential
        >>> layer = S().transformer_encoder_layer(32, 4, dim_feedforward=64)
        >>> model = (S(input_shape=(16,)).embedding(100, 32).positional_encoding(32)
        ...          .transformer_encoder(layer, 2).flatten().linear(2))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("transformer_encoder", (encoder_layer, num_layers, norm), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def transformer_decoder(self, decoder_layer, num_layers, memory, norm=None):
        """Append ``num_layers`` copies of ``decoder_layer`` (a ``Sequential``
        holding a :meth:`transformer_decoder_layer` built without
        ``memory``), each attending to the output of layer ``memory``, then
        ``norm``, as PyTorch's ``nn.TransformerDecoder``.

        Parameters
        ----------
        decoder_layer : Sequential
        num_layers : int
        memory : int
            The layer whose output every copy attends to (-1: the model
            input).
        norm : Sequential or None, default None

        Examples
        --------
        >>> import mojolearn
        >>> S = mojolearn.Sequential
        >>> layer = S().transformer_decoder_layer(16, 2, 32, dropout=0.0, tgt_is_causal=True)
        >>> model = (S(input_shape=(8, 16)).linear(16)
        ...          .transformer_decoder(layer, 2, memory=-1).flatten().linear(4))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("transformer_decoder", (decoder_layer, num_layers, memory, norm), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # nn-attention end

    # nn-conv begin
    def conv_transpose1d(self, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1,
                         bias=True, dilation=1):
        """Append a 1-D transposed convolution of ``(channels, length)``
        samples, as PyTorch's ``nn.ConvTranspose1d`` (the gradient of
        :meth:`conv1d` with respect to its input, so it is often used to
        upsample in a decoder).

        The output length is ``(length - 1) * stride - 2 * padding +
        dilation * (kernel_size - 1) + output_padding + 1``. The weight is
        ``(channels, out_channels // groups, kernel_size)`` and the bias
        ``(out_channels,)``, both initialized uniformly in
        ``[-1 / sqrt(fan_in), 1 / sqrt(fan_in)]`` with ``fan_in =
        out_channels // groups * kernel_size``.

        Parameters
        ----------
        out_channels : int
            Number of output channels.
        kernel_size : int
            Kernel length.
        stride : int, default 1
            Step between the positions an input value is spread to.
        padding : int, default 0
            ``dilation * (kernel_size - 1) - padding`` zeros are added at both
            ends of the output.
        output_padding : int, default 0
            Extra length added at the end of the output; smaller than
            ``stride``.
        groups : int, default 1
            Number of channel groups; it divides the channels and
            ``out_channels``.
        bias : bool, default True
            Whether to add a learned bias.
        dilation : int, default 1
            Spacing between kernel taps.

        Example: a convolutional autoencoder over ``(1, 32)`` signals::

            model = (mojolearn.Sequential(input_shape=(1, 32))
                     .conv1d(8, 5, stride=2, padding=2).tanh()
                     .conv_transpose1d(1, 4, stride=2, padding=1).flatten())
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("conv_transpose1d", (out_channels, kernel_size, stride, padding, output_padding, groups, bias, dilation), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def conv_transpose2d(self, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1,
                         bias=True, dilation=1):
        """Append a 2-D transposed convolution of ``(channels, height,
        width)`` samples with square kernels, as PyTorch's
        ``nn.ConvTranspose2d``: :meth:`conv_transpose1d` along both spatial
        axes. The weight is ``(channels, out_channels // groups,
        kernel_size, kernel_size)``.

        Example: double the height and width of 16-channel feature maps::

            model.conv_transpose2d(8, 4, stride=2, padding=1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("conv_transpose2d", (out_channels, kernel_size, stride, padding, output_padding, groups, bias, dilation), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def adaptive_avg_pool2d(self, output_size):
        """Append an adaptive average pooling of ``(channels, height,
        width)`` samples to ``(channels, out_height, out_width)``, as
        PyTorch's ``nn.AdaptiveAvgPool2d``: output ``(i, j)`` is the mean of
        rows ``floor(i * height / out_height)`` to ``ceil((i + 1) * height /
        out_height)`` (exclusive) and the columns likewise, so any output
        size works.

        Parameters
        ----------
        output_size : int or tuple
            ``out_height`` and ``out_width``, one int for both; ``None`` in
            the tuple keeps that axis's size.

        Example::

            model.conv2d(16, 3, padding=1).relu().adaptive_avg_pool2d((4, 4)).flatten().linear(10)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("adaptive_avg_pool2d", (output_size,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def adaptive_max_pool2d(self, output_size):
        """Append an adaptive max pooling of ``(channels, height, width)``
        samples, as PyTorch's ``nn.AdaptiveMaxPool2d``: the windows of
        :meth:`adaptive_avg_pool2d`, each output the largest value of its
        window (of equal values the first in row-major order receives the
        gradient).

        Example::

            model.adaptive_max_pool2d(2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("adaptive_max_pool2d", (output_size,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def adaptive_max_pool1d(self, output_size):
        """Append an adaptive max pooling of ``(channels, length)`` samples
        to ``(channels, output_size)``, as PyTorch's ``nn.AdaptiveMaxPool1d``:
        output ``i`` is the largest value of positions ``floor(i * length /
        output_size)`` to ``ceil((i + 1) * length / output_size)``
        (exclusive).

        Example::

            model.conv1d(16, 5, padding=2).relu().adaptive_max_pool1d(4).flatten().linear(2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("adaptive_max_pool1d", (output_size,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def global_max_pool(self):
        """Append a global max pooling: each channel of a ``(channels,
        length)`` or ``(channels, height, width)`` sample becomes its largest
        value, giving ``(channels,)`` (PyTorch's ``AdaptiveMaxPool1d(1)`` or
        ``AdaptiveMaxPool2d(1)`` followed by a flatten). Of equal values the
        first receives the gradient.

        Example::

            model.conv1d(32, 3, padding=1).relu().global_max_pool().linear(2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("global_max_pool", (), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def zero_pad1d(self, padding):
        """Append zero padding of ``(channels, length)`` samples, as
        PyTorch's ``nn.ZeroPad1d``: ``padding`` zeros at both ends, or
        ``(left, right)``. A negative pad removes values.

        Example::

            model.zero_pad1d((2, 0))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("zero_pad1d", (padding,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def zero_pad2d(self, padding):
        """Append zero padding of ``(channels, height, width)`` samples, as
        PyTorch's ``nn.ZeroPad2d``: ``padding`` zeros on every side, or
        ``(left, right, top, bottom)``. A negative pad removes values.

        Example::

            model.zero_pad2d(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("zero_pad2d", (padding,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def constant_pad1d(self, padding, value):
        """Append constant padding of ``(channels, length)`` samples with
        ``value``, as PyTorch's ``nn.ConstantPad1d``: ``padding`` at both
        ends, or ``(left, right)``. A negative pad removes values.

        Example::

            model.constant_pad1d(2, -1.0)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("constant_pad1d", (padding, value), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def constant_pad2d(self, padding, value):
        """Append constant padding of ``(channels, height, width)`` samples
        with ``value``, as PyTorch's ``nn.ConstantPad2d``: ``padding`` on
        every side, or ``(left, right, top, bottom)``.

        Example::

            model.constant_pad2d((1, 1, 2, 0), 0.5)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("constant_pad2d", (padding, value), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def reflection_pad1d(self, padding):
        """Append reflection padding of ``(channels, length)`` samples, as
        PyTorch's ``nn.ReflectionPad1d``: the values mirrored at each end,
        the end value itself not repeated. ``padding`` (both ends) or
        ``(left, right)``, each smaller than the length.

        Example::

            model.reflection_pad1d(2).conv1d(8, 5)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("reflection_pad1d", (padding,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def reflection_pad2d(self, padding):
        """Append reflection padding of ``(channels, height, width)``
        samples, as PyTorch's ``nn.ReflectionPad2d``: ``padding`` (every
        side) or ``(left, right, top, bottom)``, each smaller than the
        padded axis.

        Example::

            model.reflection_pad2d(1).conv2d(16, 3)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("reflection_pad2d", (padding,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def replication_pad1d(self, padding):
        """Append replication padding of ``(channels, length)`` samples, as
        PyTorch's ``nn.ReplicationPad1d``: each end value repeated.
        ``padding`` (both ends) or ``(left, right)``.

        Example::

            model.replication_pad1d((4, 0))
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("replication_pad1d", (padding,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def replication_pad2d(self, padding):
        """Append replication padding of ``(channels, height, width)``
        samples, as PyTorch's ``nn.ReplicationPad2d``: the edge values
        repeated. ``padding`` (every side) or ``(left, right, top,
        bottom)``.

        Example::

            model.replication_pad2d(1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("replication_pad2d", (padding,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def upsample(self, size=None, scale_factor=None, mode="nearest", align_corners=None):
        """Append upsampling of ``(channels, length)`` or ``(channels,
        height, width)`` samples, as PyTorch's ``nn.Upsample``.

        Parameters
        ----------
        size : int or tuple, optional
            The output length, or ``(height, width)`` (one int for both).
        scale_factor : float, optional
            The output size is ``floor(size * scale_factor)`` on each spatial
            axis. Give either ``size`` or ``scale_factor``. It is stored as a
            float32.
        mode : {'nearest', 'linear', 'bilinear'}, default 'nearest'
            ``'nearest'`` copies the value at ``floor(i * scale)``;
            ``'linear'`` (``(channels, length)`` samples) and ``'bilinear'``
            (``(channels, height, width)`` samples) interpolate between the
            two nearest values on each axis. ``scale`` is ``input_size /
            output_size``, or ``1 / scale_factor`` when one is given.
        align_corners : bool or None, default None
            For ``'linear'`` and ``'bilinear'``: True aligns the corner
            values of input and output; None or False uses PyTorch's
            half-pixel rule.

        Example: a decoder that doubles its feature maps twice::

            model.upsample(scale_factor=2).conv2d(8, 3, padding=1).relu() \
                 .upsample(scale_factor=2, mode="bilinear").conv2d(1, 3, padding=1)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("upsample", (size, scale_factor, mode, align_corners), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def pixel_shuffle(self, upscale_factor):
        """Append a pixel shuffle, as PyTorch's ``nn.PixelShuffle``:
        ``(channels * r * r, height, width)`` samples become ``(channels,
        height * r, width * r)``, output ``[c, h * r + i, w * r + j]`` being
        input ``[c * r * r + i * r + j, h, w]`` with ``r = upscale_factor``.

        Example: sub-pixel upsampling by 2::

            model.conv2d(4 * 3, 3, padding=1).pixel_shuffle(2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("pixel_shuffle", (upscale_factor,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)

    def pixel_unshuffle(self, downscale_factor):
        """Append a pixel unshuffle, the inverse of :meth:`pixel_shuffle`
        (PyTorch's ``nn.PixelUnshuffle``): ``(channels, height * r, width *
        r)`` samples become ``(channels * r * r, height, width)``.

        Example::

            model.pixel_unshuffle(2)
        """
        return _SEQUENTIAL_ENTRY(self, "add", ("pixel_unshuffle", (downscale_factor,), _SEQUENTIAL_NO_KEYWORDS), _SEQUENTIAL_CONTEXT)
    # nn-conv end

    @property
    def layers(self):
        """The layers in order: ``(kind, arg0, arg1, float_arg)`` tuples,
        and ``(kind, arguments, float_arg)`` for ``reshape``, ``permute``,
        ``flatten``, ``conv2d`` and the pools, with ``arguments`` the
        layer's six integer arguments."""
        return _SEQUENTIAL_ENTRY(self, "layers", (), _SEQUENTIAL_CONTEXT)

    def compile(self, loss="mse", optimizer="adam", lr=1e-3, *, momentum=None, nesterov=False,
                beta1=0.9, beta2=0.999, eps=None, weight_decay=None, schedule="constant",
                step_size=1, gamma=None, huber_delta=1.0, tol=1e-4, n_iter_no_change=0,
                reduction="mean", pos_weight=1.0, beta=1.0, blank=0, zero_infinity=False,
                alpha=0.99, centered=False, lr_decay=0.0, initial_accumulator_value=0.0,
                max_grad_norm="auto", trust_clip=False, always_adapt=False,
                milestones=None, T_max=None, eta_min=0.0, T_0=None, T_mult=1,
                warmup_steps=0, total_steps=None, pct_start=0.3, anneal_strategy="cos",
                div_factor=25.0, final_div_factor=1e4, three_phase=False,
                factor=None, patience=10, threshold=1e-4, cooldown=0, min_lr=0.0, cycle_momentum=True,
                param_groups=None, no_decay=None,
                start_factor=1.0 / 3, end_factor=1.0, total_iters=5, power=1.0,
                base_lr=None, max_lr=None, step_size_up=2000, step_size_down=None, mode="triangular",
                scale_fn=None, scale_mode="cycle", momentum_decay=4e-3, decoupled_weight_decay=False,
                rho=0.9, clip_grad_value=None, accumulation_steps=1,
                log_input=True, full=False, margin=1.0, ignore_index=None, p=1):
        """Choose the loss, optimizer and learning-rate schedule.

        Parameters
        ----------
        loss : {'mse', 'l1', 'smooth_l1', 'huber', 'cross_entropy', 'nll', 'bce_with_logits', 'kl_div', \
'ctc', 'dice', 'dice_ce', 'token_cross_entropy', 'bce', 'poisson_nll', 'soft_margin', 'multilabel_soft_margin', \
'hinge_embedding', 'multi_margin'}, default 'mse'
            The loss of PyTorch's module of the same name: ``mse``
            (``MSELoss``), ``l1`` (``L1Loss``, the absolute error),
            ``smooth_l1`` (``SmoothL1Loss``: ``0.5 d**2 / beta`` where
            ``|d| < beta``, else ``|d| - 0.5 beta``) and ``huber``
            (``HuberLoss``) take real targets of the output's shape.
            ``cross_entropy`` takes logits and integer class labels;
            ``nll`` (``NLLLoss``) takes log-probabilities, one a class,
            and integer class labels; ``bce_with_logits``
            (``BCEWithLogitsLoss``) takes one logit per row and binary
            labels, computed stably from the logits; ``kl_div``
            (``KLDivLoss`` with ``log_target=False``) takes
            log-probabilities and target probabilities of the output's
            shape, ``sum y (log y - x)``, zero where ``y`` is zero;
            ``ctc`` (``CTCLoss``) takes each step's log-probabilities of a
            model whose samples are ``(length, classes)`` and that ends in
            :meth:`log_softmax`, and label sequences with their
            ``target_lengths`` (:meth:`fit`): the negative log-likelihood
            of the labels over every alignment of the sample's steps;
            ``dice`` (MONAI's ``DiceLoss`` with ``softmax=True``) and
            ``dice_ce`` (MONAI's ``DiceCELoss``: ``dice`` plus the
            cross-entropy over the channels at every pixel) train a
            segmentation model ending in a convolution, whose samples are
            ``(classes, height, width)`` logits (:func:`UNet`), on masks of
            that shape, one channel a class (one-hot or soft;
            ``(n_samples, classes, height, width)`` or the same values flat
            per sample): ``1 - (2 sum p y + 1e-5) / (sum p + sum y + 1e-5)``
            for every sample and class, ``p`` the softmax over the classes
            (the sigmoid for one class), averaged over the samples and
            classes; one class takes the binary cross-entropy with logits;
            ``token_cross_entropy`` trains a model ending in
            :meth:`lm_head` on ``(n_samples, length)`` int32 token ids.
            These take targets of the output's shape: ``bce``
            (``BCELoss``) takes probabilities, a model ending in
            :meth:`sigmoid`, and targets in ``[0, 1]``, each log clamped at
            -100 as PyTorch does; ``poisson_nll`` (``PoissonNLLLoss``) takes
            the log of the rate (``log_input=True``: ``exp(x) - y x``) or the
            rate (``x - y log(x + 1e-8)``) and counts, with the Stirling
            term for counts above 1 when ``full``; ``soft_margin``
            (``SoftMarginLoss``, ``log(1 + exp(-y x))``) and
            ``hinge_embedding`` (``HingeEmbeddingLoss``: ``x`` where ``y``
            is 1, ``max(0, margin - x)`` where it is -1) take labels 1 and
            -1; ``multilabel_soft_margin`` (``MultiLabelSoftMarginLoss``)
            takes one logit a class and 0 / 1 labels, each sample's mean
            over its classes of the binary cross-entropy with logits.
            ``multi_margin`` (``MultiMarginLoss``) takes one score a class
            and class labels: each sample's sum, over the classes ``i``
            other than its own ``y``, of ``max(0, margin - x[y] + x[i]) **
            p``, divided by the classes; :meth:`predict` gives the label of
            the largest score.
        optimizer : {'sgd', 'momentum', 'adam', 'adamw', 'rmsprop', 'adagrad', 'lamb', 'adafactor', \
'nadam', 'radam', 'adamax', 'adadelta'}, default 'adam'
            ``'momentum'`` is SGD with ``momentum``. ``'rmsprop'``,
            ``'adagrad'``, ``'nadam'``, ``'radam'``, ``'adamax'`` and
            ``'adadelta'`` follow ``torch.optim.RMSprop``, ``Adagrad``,
            ``NAdam``, ``RAdam``, ``Adamax`` and ``Adadelta``; ``'lamb'`` is LAMB as in timm's
            ``Lamb`` (bias correction and gradient averaging on, the
            layer-wise trust ratio applied to each parameter tensor).
            Adafactor uses row and column variances for a matrix and one variance
            per entry for a vector. It accepts the same parameter ranks as standalone
            Adafactor. Its decay exponent is -0.8, its RMS clipping threshold is 1,
            and its parameter-scale floor is 0.001. The scalar eps sets its first
            epsilon (default: float32 machine epsilon).
        lr : float, default 1e-3
            Learning rate (> 0); the peak rate of ``'one_cycle'``,
            ``'linear_warmup'`` and ``'warmup_cosine'``. The default is
            1e-3 for every optimizer (PyTorch's own defaults are 1e-2 for
            RMSprop and Adagrad, 2e-3 for NAdam and Adamax, 1.0 for
            Adadelta).
        momentum : float or None, default None
            Momentum of ``'momentum'`` (None: 0.9) and of ``'rmsprop'``
            (None: 0).
        nesterov : bool, default False
            Nesterov momentum for ``'momentum'``.
        beta1, beta2 : float
            Moment decays of ``'adam'``, ``'adamw'``, ``'lamb'``,
            ``'nadam'``, ``'radam'`` and ``'adamax'`` (PyTorch's
            ``betas``).
        eps : float or None, default None
            Denominator term. None: 1e-8, or 1e-10 for ``'adagrad'`` and
            1e-6 for ``'lamb'`` and ``'adadelta'``.
        weight_decay : float or None, default None
            L2 penalty (sgd, momentum, adam, rmsprop, adagrad, adamax,
            adadelta, and nadam and radam unless
            ``decoupled_weight_decay``) or decoupled decay (adamw, lamb).
            None: 0, or 0.01 for ``'lamb'``.
        schedule : str, default 'constant'
            The learning-rate schedule:

            - ``'constant'``.
            - ``'step'``: times ``gamma`` every ``step_size`` epochs.
            - ``'multi_step'``: times ``gamma`` at each epoch in
              ``milestones``.
            - ``'exponential'``: times ``gamma`` every epoch.
            - ``'cosine'``: ``eta_min + (lr - eta_min)(1 + cos(pi e /
              T_max)) / 2`` at epoch ``e``, PyTorch's closed form: past
              ``T_max`` epochs the rate rises again over the next
              ``T_max``, a period of ``2 T_max``.
            - ``'cosine_warm_restarts'``: the same cosine over cycles of
              ``T_0`` epochs, each ``T_mult`` times the last.
            - ``'linear_warmup'``: per optimizer step, rises linearly to
              ``lr`` over ``warmup_steps`` steps, then falls linearly to 0
              at ``total_steps``.
            - ``'one_cycle'``: ``torch.optim.lr_scheduler.OneCycleLR`` per
              optimizer step with ``max_lr=lr`` over ``total_steps`` steps;
              it cycles the learning rate only, so it needs
              ``cycle_momentum=False``.
            - ``'reduce_on_plateau'``: ``ReduceLROnPlateau`` in ``'min'``
              mode on the validation loss when ``fit`` has
              ``validation_data``, else on the epoch's training loss.
            - ``'linear'``: ``LinearLR`` per epoch, ``lr`` times a factor
              moving linearly from ``start_factor`` to ``end_factor`` over
              ``total_iters`` epochs.
            - ``'constant_factor'``: ``ConstantLR`` per epoch, ``lr`` times
              ``factor`` for the first ``total_iters`` epochs, then ``lr``.
            - ``'polynomial'``: ``PolynomialLR`` per epoch, ``lr (1 -
              min(e, total_iters) / total_iters) ** power``.
            - ``'cyclic'``: ``CyclicLR`` per optimizer step between
              ``base_lr`` and ``max_lr`` (``mode`` ``'triangular'``,
              ``'triangular2'`` or ``'exp_range'``); it cycles the learning
              rate only, so it needs ``cycle_momentum=False``.
            - ``'warmup_cosine'``: per optimizer step, rises linearly to
              ``lr`` over ``warmup_steps`` steps, then follows a cosine to
              ``eta_min`` at ``total_steps`` and stays there.

            PyTorch's schedulers keep their closed forms here (the value at
            each epoch or step is the formula's, rounded once to float32).
        step_size : int, default 1
            Epochs between ``'step'`` decays.
        gamma : float or None, default None
            Decay factor of ``'step'``, ``'multi_step'`` and ``'exponential'``
            (None: 0.1), and of ``'cyclic'`` in ``'exp_range'`` mode (None:
            1.0).
        huber_delta : float, default 1.0
            Threshold of the Huber loss.
        reduction : {'mean', 'sum', 'batchmean'}, default 'mean'
            How a batch's terms become its loss, as in PyTorch: ``'mean'``
            averages over the elements (over the samples for
            ``cross_entropy`` and ``nll``; for ``ctc``, each sample's loss
            divided by its target length, then averaged over the samples;
            for ``dice``, over the samples and classes, and ``dice_ce`` adds
            that to the cross-entropy averaged over the pixels),
            ``'sum'`` adds them (for ``multilabel_soft_margin``, each
            sample's mean over its classes), and
            ``'batchmean'`` (``kl_div`` only) sums and divides by the
            samples, the divergence per sample. ``loss_curve_`` holds each
            epoch's loss per sample (the mean of the batch losses, weighted
            by their samples, for a mean; the summed loss over the
            samples for a sum). ``token_cross_entropy`` takes ``'mean'``.
        pos_weight : float, default 1.0
            Weight of the positive term of ``bce_with_logits`` (> 0), the
            same for every output: ``-[pos_weight y log s + (1 - y)
            log(1 - s)]``, ``s`` the sigmoid of the logit.
        beta : float, default 1.0
            Threshold of ``smooth_l1`` (>= 0; 0 is the L1 loss).
        blank : int, default 0
            The class index of the ``ctc`` blank (a class of the model's
            output that no label may use).
        zero_infinity : bool, default False
            ``ctc`` only: a sample whose labels no alignment of its steps
            can produce (more labels, with the blanks needed between
            repeats, than steps) has an infinite loss; True gives it loss
            0 and no gradient instead.
        tol, n_iter_no_change : float, int
            Stop when the epoch loss has not improved by more than ``tol``
            for ``n_iter_no_change`` epochs; 0 trains every epoch.
        alpha : float, default 0.99
            Smoothing constant of ``'rmsprop'``.
        centered : bool, default False
            Centered ``'rmsprop'`` (normalize by the estimated variance);
            available without momentum.
        lr_decay : float, default 0.0
            Learning-rate decay of ``'adagrad'``.
        initial_accumulator_value : float, default 0.0
            Starting value of ``'adagrad'``'s sum of squares.
        max_grad_norm : float, None or 'auto', default 'auto'
            Clip the norm of all the gradients together to this value
            before each update, as ``torch.nn.utils.clip_grad_norm_``; None
            or 0 does not clip. ``'auto'`` does not clip, except with
            ``'lamb'``, where it is timm's default 1.0. ``'lamb'`` clips
            inside its own update.
        clip_grad_value : float or None, default None
            Clamp every gradient to ``[-clip_grad_value, clip_grad_value]``
            before each update (after ``max_grad_norm``), as
            ``torch.nn.utils.clip_grad_value_``; None or 0 does not clamp.
        accumulation_steps : int, default 1
            Batches whose gradients are averaged into one optimizer step:
            the optimizer steps after every ``accumulation_steps`` batches
            and after an epoch's last batch, with the mean gradient of the
            batches since its last step. The schedules that move per
            optimizer step count these steps.
        trust_clip, always_adapt : bool, default False
            ``'lamb'``: clip the trust ratio to 1; apply the trust ratio
            even without weight decay.
        milestones : sequence of int or None, default None
            ``'multi_step'``: 1 to 8 rising epochs.
        T_max : int or None, default None
            ``'cosine'``: epochs of the half cosine (required).
        eta_min : float, default 0.0
            The lowest rate of ``'cosine'``, ``'cosine_warm_restarts'`` and
            ``'warmup_cosine'``.
        T_0 : int or None, default None
            ``'cosine_warm_restarts'``: epochs of the first cycle (required).
        T_mult : int, default 1
            ``'cosine_warm_restarts'``: growth of each cycle.
        warmup_steps : int, default 0
            ``'linear_warmup'`` and ``'warmup_cosine'``: optimizer steps of
            the warmup.
        total_steps : int or None, default None
            ``'linear_warmup'``, ``'warmup_cosine'`` and ``'one_cycle'``: the
            optimizer steps of the schedule (required). A ``'one_cycle'``
            fit may not run more.
        pct_start, anneal_strategy, div_factor, final_div_factor, three_phase
            ``'one_cycle'``: as ``OneCycleLR`` (defaults 0.3, ``'cos'``, 25,
            1e4, False).
        cycle_momentum : bool, default True
            ``'one_cycle'`` and ``'cyclic'``: PyTorch's default True also
            cycles the momentum, which these schedules do not; pass False
            (True is refused with that reason).
        factor, patience, threshold, cooldown, min_lr
            ``'reduce_on_plateau'``: as ``ReduceLROnPlateau`` (defaults 0.1,
            10, 1e-4 relative, 0, 0). ``factor`` is also
            ``'constant_factor'``'s (``ConstantLR``'s default 1/3); None
            takes the schedule's default.
        start_factor, end_factor, total_iters : float, float, int
            ``'linear'``: as ``LinearLR`` (defaults 1/3, 1.0, 5 epochs);
            ``total_iters`` is also the epochs of ``'constant_factor'`` and
            ``'polynomial'`` (default 5).
        power : float, default 1.0
            ``'polynomial'``: the exponent of ``PolynomialLR``.
        base_lr, max_lr : float or None
            ``'cyclic'``: the cycle's lower and upper rates; ``base_lr``
            None is ``lr`` (each parameter group's own), ``max_lr`` is
            required.
        step_size_up, step_size_down, mode, scale_mode
            ``'cyclic'``: as ``CyclicLR`` (defaults 2000 optimizer steps up,
            ``step_size_down`` None the same down, ``'triangular'``,
            ``'cycle'``).
        scale_fn : None
            ``'cyclic'``: a Python function cannot be called by a fit; any
            value but None is refused (use ``mode``).
        momentum_decay : float, default 4e-3
            ``'nadam'``: as ``torch.optim.NAdam``.
        decoupled_weight_decay : bool, default False
            ``'nadam'`` and ``'radam'``: decay the weights as AdamW does
            (``p * (1 - lr weight_decay)``) instead of adding an L2 term to
            the gradient.
        rho : float, default 0.9
            ``'adadelta'``: the running averages' decay.
        log_input, full : bool, default True, False
            ``poisson_nll``: as ``PoissonNLLLoss`` (its ``eps`` is fixed at
            PyTorch's default 1e-8; ``eps`` here is the optimizer's).
        margin : float, default 1.0
            ``hinge_embedding`` and ``multi_margin``: as
            ``HingeEmbeddingLoss`` and ``MultiMarginLoss``.
        p : {1, 2}, default 1
            ``multi_margin``: the power of each margin term, as
            ``MultiMarginLoss``.
        ignore_index : int or None, default None
            ``cross_entropy`` and ``nll``: None is PyTorch's default, -100.
            Samples whose label equals
            ``ignore_index`` add nothing to the loss or the gradient, and
            ``'mean'`` divides by the other samples of the batch (a batch
            of ignored samples only has a NaN loss), as PyTorch's
            ``ignore_index``. The label is compared with ``y``'s own values
            and is not a class of ``classes_``. It applies to :meth:`fit`
            on arrays of labels; ``validation_data``, a ``source`` and the
            training-step methods take class labels without it.
            ``token_cross_entropy``: when ``ignore_index`` is given (an
            int, -100 included), tokens whose target id equals it add
            nothing to the loss or the gradient and the mean is over the
            other tokens of the batch, in :meth:`fit`,
            ``validation_data``, :meth:`train_step`, :meth:`train_steps`,
            :meth:`loss_and_grads` and :meth:`evaluate`; None ignores no
            token.
        param_groups : list of dict or None, default None
            Optimizer settings per group of parameters, as PyTorch's
            ``param_groups``: each dict names its parameters with
            ``"layers"`` (layer indices, every parameter of those layers) or
            ``"params"`` (parameter names as :meth:`state_dict` gives them,
            such as ``"2.weight"``), and may set ``"lr"``,
            ``"weight_decay"`` and the optimizer's own settings
            (``"momentum"`` and ``"nesterov"`` for ``'momentum'``;
            ``"betas"`` or ``"beta1"`` / ``"beta2"`` and ``"eps"`` for
            ``'adam'``, ``'adamw'`` and ``'lamb'``; ``"alpha"``, ``"eps"``,
            ``"momentum"`` and ``"centered"`` for ``'rmsprop'``; ``"eps"``,
            ``"lr_decay"`` and ``"initial_accumulator_value"`` for
            ``'adagrad'``). Parameters no group names keep the settings
            passed to ``compile``. A parameter belongs to one group. The
            schedule scales every group's rate from that group's own
            ``lr``; ``'lamb'``'s gradient clip (``max_grad_norm``) is one
            norm over every group's gradients. Not available with
            ``'reduce_on_plateau'``, ``'linear'``, ``'constant_factor'``,
            ``'polynomial'``, ``'cyclic'``, ``'warmup_cosine'``,
            ``'nadam'``, ``'radam'``, ``'adamax'`` or ``'adadelta'``.
        no_decay : str or list of str or None, default None
            Parameter-name endings (``"bias"``) whose parameters train with
            ``weight_decay=0`` in whatever group they belong to.

        Returns
        -------
        Sequential
            The model.

        Examples
        --------
        >>> import mojolearn
        >>> model = mojolearn.Sequential().linear(8).relu().linear(1)
        >>> model = model.compile(loss="huber", optimizer="momentum", lr=0.01, nesterov=True)
        >>> model = model.compile(loss="smooth_l1", beta=0.5, reduction="sum")
        >>> model = model.compile(optimizer="rmsprop", lr=0.01, schedule="cosine", T_max=20)
        >>> model = model.compile(optimizer="adamw", lr=1e-3, weight_decay=0.01, no_decay="bias",
        ...                       param_groups=[{"layers": [2], "lr": 1e-2}])
        >>> model = model.compile(optimizer="radam", schedule="warmup_cosine", warmup_steps=10,
        ...                       total_steps=200, max_grad_norm=1.0, accumulation_steps=4)
        """
        # two tuples of at most 30 values: CPython builds a longer tuple literal through a list (BUILD_LIST and
        # LIST_APPEND), work in the wrapper; the native UNPACK joins them (lane nn-integrate, 2026-11-23)
        return _SEQUENTIAL_ENTRY(self, "compile", ((loss, optimizer, lr, momentum, nesterov, beta1, beta2, eps, weight_decay, schedule, step_size, gamma, huber_delta, tol, n_iter_no_change, reduction, pos_weight, beta, blank, zero_infinity),
                                                   (alpha, centered, lr_decay, initial_accumulator_value, max_grad_norm, trust_clip, always_adapt, milestones, T_max, eta_min, T_0, T_mult, warmup_steps, total_steps, pct_start, anneal_strategy, div_factor, final_div_factor, three_phase, factor, patience, threshold, cooldown, min_lr, cycle_momentum),
                                                   (param_groups, no_decay),
                                                   (start_factor, end_factor, total_iters, power, base_lr, max_lr, step_size_up, step_size_down, mode, scale_fn, scale_mode, momentum_decay, decoupled_weight_decay, rho, clip_grad_value, accumulation_steps, log_input, full, margin, ignore_index, p)), _SEQUENTIAL_CONTEXT)

    # ------------------------------------------------------------ description
    def _program(self, n_features, sample=None):
        return _SEQUENTIAL_ENTRY(self, "program", (n_features, sample), _SEQUENTIAL_CONTEXT)

    def _table(self):
        return _SEQUENTIAL_ENTRY(self, "table", (), _SEQUENTIAL_CONTEXT)


    # ------------------------------------------------------------ training
    def fit(self, X=None, y=None, *, epochs=10, batch_size=None, shuffle=None, seed=0, resume=False,
            validation_data=None, restore_best_weights=False, lengths=None, target_lengths=None, source=None,
            steps=None, graph=None):
        """Train the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples, ...)
            Training inputs: a bool, integer, float16, float32 or float64
            array, used as float32. A 2-D array may have any memory layout;
            an array of 3 or more dimensions (one sample per index of the
            first axis) must be C-contiguous. None with ``source``.
        y : array-like
            Targets: (n_samples,) or (n_samples, n_outputs) for ``mse``,
            ``l1``, ``smooth_l1``, ``huber`` and ``kl_div`` (target
            probabilities for ``kl_div``); one label per row for
            ``cross_entropy`` and ``nll`` (any number of classes, one model
            output per class) and ``bce_with_logits``
            (two classes, one model output); the ``(n_samples, length)``
            int32 next-token ids for ``token_cross_entropy``; for ``ctc``,
            the ``(n_samples, max_target_length)`` label sequences (class
            indices other than ``blank``), each padded past its target
            length with any value. None with ``source``.
        epochs : int, default 10
            Passes over the data (with ``resume=True``, passes added to
            the ones already run).
        batch_size : int or None, default None
            Rows per optimizer step. None uses 32, or the previous fit's
            batch size when resuming.
        shuffle : bool or None, default None
            Visit the rows in a new random order every epoch. None uses
            True, or the previous fit's choice when resuming.
        seed : int, default 0
            Seed of the parameter initialization and the row order. A
            resumed fit keeps the seed of the fit it continues.
        resume : bool, default False
            Continue the previous fit (or the training state loaded with
            :meth:`from_checkpoint`) instead of starting over: the
            parameters, the optimizer state, the epoch and step counters
            and the row order carry on, so ``fit(epochs=2)`` followed by
            ``fit(epochs=2, resume=True)`` gives the same parameters as
            ``fit(epochs=4)``. Pass the same training data.
        validation_data : tuple of (X, y), tuple of (X, y, lengths) or None, default None
            Held-out data evaluated after each epoch with dropout disabled.
            When provided, early stopping monitors its loss. Monitoring
            starts afresh for each fit call. With ``lengths``, pass the
            validation samples' lengths as the third item: their padded steps
            are masked as the training samples' are.
        restore_best_weights : bool, default False
            With validation data, restore the best epoch's parameters,
            optimizer and counters together. ``n_iter_`` is the retained
            epoch; ``epochs_run_`` counts epochs executed in this call.
            ``best_epoch_`` names the best absolute epoch and
            ``validation_loss_curve_`` keeps every validation loss from
            this call. Resuming continues from the retained epoch.
        lengths : array-like of int of shape (n_samples,) or None, default None
            For models with recurrent layers (:meth:`lstm`, :meth:`gru`,
            :meth:`rnn`): each sample's number of valid steps, from 1 to the
            padded length of the sequence axis. Steps past a sample's length
            are padding: their values are ignored, they do not change the
            recurrent state, and the recurrent layers' outputs there repeat
            the state at the sample's last valid step, so the last step holds
            each sample's final state. None treats every step as valid. With
            ``validation_data``, give its lengths too:
            ``validation_data=(X_val, y_val, lengths_val)``. With ``ctc`` they are also the number of
            output steps each sample's alignment uses.
        target_lengths : array-like of int of shape (n_samples,) or None, default None
            ``ctc`` only (and required there): each sample's number of
            labels, from 0 to the width of ``y``. Not combined with
            ``validation_data``.
        source : mojolearn.ops.BatchSource or None, default None
            Train on batches streamed from sharded files on disk instead of
            ``X`` and ``y``: a source opened with ``inputs=("steps",)`` and
            ``target="targets"``. Each record is one sample of up to
            ``max_length`` steps of ``n_features`` values; every batch is
            padded to the model's sequence length and, for a model with
            recurrent layers, masked by each record's length (the
            ``lengths`` of an array fit). The targets are each record's
            target row: ``n_outputs`` values for ``mse``, ``l1``,
            ``smooth_l1``, ``huber`` and ``kl_div``; one class index
            (``classes_`` is ``0 .. n_classes - 1``) for ``cross_entropy``,
            ``nll`` and ``bce_with_logits``; the token ids for
            ``token_cross_entropy``. The batch size, shuffling and order are
            the source's. One iteration (one ``loss_curve_`` value) is the
            rest of the source's current epoch; the next batch is read from
            disk while the current one trains. ``validation_data`` (arrays
            padded to the model's sequence length, with their lengths for
            a model with recurrent layers) is evaluated at the end of every
            pass over the source; early stopping, ``reduce_on_plateau`` and
            ``restore_best_weights`` monitor it there (they need
            ``validation_data``). The training state records the source's
            consumed position, so :meth:`save_checkpoint`,
            :meth:`from_checkpoint` and ``fit(source=..., resume=True)``
            continue with the next batch, in another process too (the
            shards must be sealed with ``BatchSource.seal``). Not combined
            with the ``ctc`` loss.
        steps : int or None, default None
            With ``source``: train at most this many batches in this call.
        graph : array of int of shape (2, edges), tuple or None, default None
            For models with graph layers (:meth:`gcn_conv`, :meth:`sage_conv`,
            :meth:`gat_conv`, :meth:`gin_conv`): the edge index (row 0 the
            source nodes, row 1 the targets), or ``(edge_index,
            edge_weight)`` with one weight per edge (read by
            :meth:`gcn_conv`). ``X`` holds one sample, ``(1, nodes,
            channels)``.

        Returns
        -------
        Sequential
            The fitted model, with ``params_``, ``loss_curve_``, ``n_iter_``
            and ``n_features_in_`` set (and ``classes_`` for classifiers).
        """
        return _SEQUENTIAL_ENTRY(self, "fit", (X, y, epochs, batch_size, shuffle, seed, resume, validation_data, restore_best_weights, lengths, target_lengths, source, steps, graph), _SEQUENTIAL_CONTEXT)

    def train_step(self, X, y, *, seed=0, lengths=None, target_lengths=None):
        """Train on one batch: forward, loss, backward and one optimizer step.

        The batch is every row of ``X``, in order. One call does exactly
        what one batch of ``fit(X, y, epochs=1, batch_size=len(X),
        shuffle=False)`` does, with the loss, optimizer and schedule chosen
        with :meth:`compile`. The parameters, the optimizer state and the
        step counter carry over from call to call and from :meth:`fit`:
        ``fit(..., resume=True)`` after steps continues from them, and
        :meth:`state_dict` and :meth:`save_checkpoint` see every step. A
        step ends no epoch: an epoch-based schedule keeps its rate until a
        :meth:`fit` runs the next epoch; a per-step schedule
        (``'linear_warmup'``, ``'one_cycle'``) advances with each step.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples, ...)
            The batch's inputs, as :meth:`fit` takes them.
        y : array-like
            The batch's targets, as :meth:`fit` takes them, except that
            ``cross_entropy``, ``nll`` and ``bce_with_logits`` take class
            indices, from 0 to the number of classes minus 1 (positions in
            ``classes_`` once it is set), as PyTorch's losses do.
        seed : int, default 0
            Seed of the parameter initialization and the dropout masks when
            the model has no training state yet; later steps keep the seed
            of the state they continue.
        lengths : array-like of int of shape (n_samples,) or None, default None
            Each sample's number of valid steps, as :meth:`fit` takes them.
        target_lengths : array-like of int of shape (n_samples,) or None, default None
            ``ctc`` only: each sample's number of labels.

        Returns
        -------
        float
            The batch's loss, under the compiled ``reduction``.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((32, 4), dtype=np.float32)
        >>> y = X @ np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
        >>> model = mojolearn.Sequential().linear(16).relu().linear(1).compile(loss="mse", lr=0.01)
        >>> for start in range(0, 32, 8):
        ...     loss = model.train_step(X[start:start + 8], y[start:start + 8])
        """
        return _SEQUENTIAL_ENTRY(self, "train_step", (X, y, seed, lengths, target_lengths), _SEQUENTIAL_CONTEXT)

    def train_steps(self, X, y, *, seed=0, lengths=None, target_lengths=None):
        """Train on several batches in one call: one :meth:`train_step` per batch, in order.

        The batches are stacked on a leading axis: ``X[k]`` and ``y[k]``
        are batch ``k``. The whole loop runs natively, with nothing read
        back between steps, and gives exactly the parameters, optimizer
        state and losses of calling :meth:`train_step` on each batch in
        turn, which are also the batches of ``fit(X.reshape(-1, ...),
        y.reshape(-1, ...), epochs=1, batch_size=batch_size,
        shuffle=False)`` (a fit then also ends an epoch). With
        ``accumulation_steps`` above 1, the steps group the batches of this
        call as that fit's epoch does.

        Parameters
        ----------
        X : array-like of shape (steps, batch_size, n_features) or (steps, batch_size, ...)
            The batches' inputs, one batch per entry of the first axis.
        y : array-like of shape (steps, batch_size, ...)
            The batches' targets, as :meth:`train_step` takes them for one
            batch, stacked the same way.
        seed : int, default 0
            As :meth:`train_step`.
        lengths : array-like of int of shape (steps, batch_size) or None, default None
            Each sample's number of valid steps.
        target_lengths : array-like of int of shape (steps, batch_size) or None, default None
            ``ctc`` only: each sample's number of labels.

        Returns
        -------
        ndarray of float32 of shape (steps,)
            Each batch's loss, under the compiled ``reduction``.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((4, 8, 4), dtype=np.float32)
        >>> y = X @ np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
        >>> model = mojolearn.Sequential().linear(16).relu().linear(1).compile(loss="mse", lr=0.01)
        >>> losses = model.train_steps(X, y)
        >>> losses.shape
        (4,)
        """
        return _SEQUENTIAL_ENTRY(self, "train_steps", (X, y, seed, lengths, target_lengths), _SEQUENTIAL_CONTEXT)

    def loss_and_grads(self, X, y, *, seed=0, lengths=None, target_lengths=None):
        """The loss of one batch and the gradient of every parameter, without a step.

        The forward and backward of :meth:`train_step` on the batch of
        every row of ``X``, with the same dropout masks; the optimizer
        state and the step counter do not change. ``loss_and_grads``
        followed by :meth:`apply_gradients` with the gradient it returned
        gives the same parameters as one :meth:`train_step`, so a custom
        loop can change the gradient in between, or several devices can
        sum theirs.

        Parameters
        ----------
        X, y, seed, lengths, target_lengths
            As :meth:`train_step`.

        Returns
        -------
        loss : float
            The batch's loss, under the compiled ``reduction``.
        grads : ndarray of float32 of shape (n_params,)
            The gradient of the loss with respect to ``params_``, in the
            same order. A batch norm's running statistics have gradient 0;
            they are updated by the forward, as in :meth:`train_step`.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((8, 4), dtype=np.float32)
        >>> y = rng.random(8, dtype=np.float32)
        >>> model = mojolearn.Sequential().linear(8).relu().linear(1).compile(loss="mse", optimizer="sgd")
        >>> loss, grads = model.loss_and_grads(X, y)
        >>> model = model.apply_gradients(grads)
        """
        return _SEQUENTIAL_ENTRY(self, "loss_and_grads", (X, y, seed, lengths, target_lengths), _SEQUENTIAL_CONTEXT)

    def apply_gradients(self, grads):
        """One optimizer step from a given gradient.

        The step :meth:`train_step` takes after its backward, with the
        compiled optimizer and schedule, from ``grads`` in place of the
        computed gradient; the step counter advances by one.

        Parameters
        ----------
        grads : array-like of shape (n_params,)
            One gradient value per parameter, in ``params_`` order, as
            :meth:`loss_and_grads` returns it.

        Returns
        -------
        Sequential
            The model, with the updated parameters.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((8, 4), dtype=np.float32)
        >>> y = rng.random(8, dtype=np.float32)
        >>> model = mojolearn.Sequential().linear(1).compile(loss="mse", optimizer="sgd", lr=0.1)
        >>> loss, grads = model.loss_and_grads(X, y)
        >>> model = model.apply_gradients(grads * 0.5)
        """
        return _SEQUENTIAL_ENTRY(self, "apply_gradients", (grads,), _SEQUENTIAL_CONTEXT)

    def forward(self, X, lengths=None):
        """The model's output on ``X`` in training mode.

        Dropout is on, with the masks the next :meth:`train_step` on these
        rows draws, and a batch norm normalizes by the batch's statistics
        (``X``'s rows are one batch). Nothing is updated: the parameters,
        a batch norm's running statistics included, stay as they are. For
        inference, use :meth:`predict`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples, ...)
            The batch's inputs, as :meth:`predict` takes them.
        lengths : array-like of int of shape (n_samples,) or None, default None
            Each sample's number of valid steps, as :meth:`predict` takes them.

        Returns
        -------
        ndarray of float32 of shape (n_samples, n_outputs)
            The raw outputs of the last layer.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((8, 4), dtype=np.float32)
        >>> y = rng.random(8, dtype=np.float32)
        >>> model = mojolearn.Sequential().linear(8).dropout(0.5).linear(1).compile(loss="mse")
        >>> loss = model.train_step(X, y)
        >>> out = model.forward(X)
        """
        return _SEQUENTIAL_ENTRY(self, "forward_train", (X, lengths), _SEQUENTIAL_CONTEXT)

    def evaluate(self, X, y, *, lengths=None, target_lengths=None):
        """The loss of one batch, without training.

        The compiled loss of every row of ``X`` in inference mode, as
        :meth:`fit` evaluates ``validation_data``: dropout is off and a batch
        norm uses its running statistics. Nothing changes: the parameters,
        the optimizer state and the step counter stay as they are.

        Parameters
        ----------
        X, y, lengths, target_lengths
            As :meth:`train_step`.

        Returns
        -------
        float
            The batch's loss, under the compiled ``reduction``.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((16, 4), dtype=np.float32)
        >>> y = rng.random(16, dtype=np.float32)
        >>> model = mojolearn.Sequential().linear(8).relu().linear(1).compile(loss="mse")
        >>> loss = model.train_step(X[:8], y[:8])
        >>> held_out = model.evaluate(X[8:], y[8:])
        """
        return _SEQUENTIAL_ENTRY(self, "evaluate", (X, y, 0, lengths, target_lengths), _SEQUENTIAL_CONTEXT)

    def next_tokens(self, X, lengths=None):
        """The greedy next token after each row of a language model.

        For a model ending in :meth:`lm_head`, the token id with the largest
        logit at each row's last position (with ``lengths``, at position
        ``lengths[i] - 1``); ties go to the lowest id. Only the ids leave
        the device.

        Parameters
        ----------
        X : array-like of shape (n_samples, length)
            Token ids, as :meth:`predict` takes them.
        lengths : array-like of int of shape (n_samples,) or None, default None
            Each row's number of real tokens, from 1 to ``length``; the
            positions after it may hold any ids (attention is causal, so they
            do not change the earlier logits).

        Returns
        -------
        ndarray of int32 of shape (n_samples,)
            The next token of each row.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> config = mojolearn.LanguageModelConfig(length=8, d_model=16, n_heads=2, n_kv=1, head_dim=8,
        ...                                        intermediate=32, n_layers=1, vocab_size=32)
        >>> model = mojolearn.LanguageModel(config)
        >>> ids = np.random.default_rng(0).integers(0, 32, (4, 9), dtype=np.int32)
        >>> loss = model.train_step(ids[:, :8], ids[:, 1:])
        >>> tokens = model.next_tokens(ids[:, :8], lengths=[8, 5, 3, 1])
        """
        return _SEQUENTIAL_ENTRY(self, "next_tokens", (X, lengths), _SEQUENTIAL_CONTEXT)

    # ------------------------------------------------------------ weight import

    def load_state_dict(self, state, *, source=None, names=None, prefix="", strict=True):
        """Load trained weights from PyTorch or a safetensors checkpoint.

        Each layer with parameters takes the tensors ``<name>.weight`` and
        ``<name>.bias``, where ``<name>`` is the layer's index in the model
        (as in a ``torch.nn.Sequential`` of the same layers, activations
        included) with ``prefix`` in front. Weights use PyTorch's layouts:
        a ``linear`` weight is ``(out_features, in_features)``, a
        ``conv2d`` weight ``(out_channels, in_channels // groups,
        kernel_size, kernel_size)``, a ``layer_norm`` weight and bias ``(width,)``.
        float16, bfloat16, float32 and float64 tensors are accepted and
        converted to float32 on the device (float16 and bfloat16 exactly,
        float64 rounded to the nearest float32).

        After loading, :meth:`predict` uses the weights, and the next
        :meth:`fit` (without ``resume``) starts from them.

        Parameters
        ----------
        state : mapping or str or path-like
            A mapping of names to tensors, such as ``module.state_dict()``
            (tensors on the CPU, or NumPy arrays), or the path of a
            ``.safetensors`` file or of a checkpoint directory
            (``model.safetensors``, or ``model.safetensors.index.json`` and
            its shards).
        source : {'torch', 'safetensors'} or None, default None
            ``'torch'`` for a mapping, ``'safetensors'`` for a path. None
            takes ``'safetensors'`` for a path and ``'torch'`` otherwise.
        names : dict or None, default None
            ``{layer index: name}`` for layers whose tensors are named
            differently, for example ``{0: "fc1", 2: "fc2"}``.
        prefix : str, default ''
            Put in front of every name, for example ``"model."``.
        strict : bool, default True
            Refuse a source that holds tensors the model does not use.

        Returns
        -------
        Sequential
            The model, with ``params_``, ``n_features_in_`` and
            ``n_outputs_`` set.

        Raises
        ------
        ValueError
            A tensor is missing, unused (with ``strict``) or of the wrong
            shape, or the model needs ``input_shape`` to size its layers.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> state = {"0.weight": rng.standard_normal((8, 4), dtype=np.float32),
        ...          "0.bias": np.zeros(8, dtype=np.float32),
        ...          "2.weight": rng.standard_normal((1, 8), dtype=np.float32),
        ...          "2.bias": np.zeros(1, dtype=np.float32)}
        >>> model = mojolearn.Sequential().linear(8).relu().linear(1)
        >>> model = model.load_state_dict(state)
        >>> pred = model.predict(rng.random((16, 4), dtype=np.float32))
        """
        return _SEQUENTIAL_ENTRY(self, "load_weights", (state, source, names, prefix, strict), _SEQUENTIAL_CONTEXT)

    def state_dict(self):
        """The model's weights by name, as ``torch.nn.Sequential`` names them.

        Each layer with parameters gives ``"<i>.weight"`` and, when it has
        one, ``"<i>.bias"``, where ``<i>`` is the layer's index in the model
        (activations included). The arrays use PyTorch's layouts: a
        ``linear`` weight is ``(out_features, in_features)``, a ``conv2d``
        weight ``(out_channels, in_channels // groups, kernel_size,
        kernel_size)``. ``model.load_state_dict(model.state_dict())`` gives
        the same parameters back, and the mapping loads into the PyTorch
        module of the same layers.

        Returns
        -------
        dict of str to ndarray of float32
            A copy of the parameters, in layer order.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> state = {"0.weight": np.ones((8, 4), dtype=np.float32), "0.bias": np.zeros(8, dtype=np.float32)}
        >>> model = mojolearn.Sequential().linear(8).load_state_dict(state)
        >>> model.state_dict()["0.weight"].shape
        (8, 4)
        """
        return _SEQUENTIAL_ENTRY(self, "export_weights", (0,), _SEQUENTIAL_CONTEXT)

    def parameters(self):
        """An iterator over the weight arrays, in :meth:`state_dict` order.

        Returns
        -------
        iterator of ndarray of float32
        """
        return _SEQUENTIAL_ENTRY(self, "export_weights", (1,), _SEQUENTIAL_CONTEXT)

    def named_parameters(self):
        """An iterator over ``(name, array)`` pairs, in :meth:`state_dict` order.

        Returns
        -------
        iterator of (str, ndarray of float32)
        """
        return _SEQUENTIAL_ENTRY(self, "export_weights", (2,), _SEQUENTIAL_CONTEXT)

    def to(self, *args, **kwargs):
        """Move the model to a device, as ``torch.nn.Module.to`` does.

        Parameters
        ----------
        device : str, optional
            ``"gpu"`` or ``"cpu"``, as the ``device`` constructor argument
            takes them.
        dtype : optional
            ``torch.float32``, NumPy's float32 or ``"float32"``. The model
            runs float32 only; any other dtype is refused.

        Returns
        -------
        Sequential
            The model itself, with its parameters, on the new device.
        """
        return _SEQUENTIAL_ENTRY(self, "to", (args, kwargs), _SEQUENTIAL_CONTEXT)

    # ------------------------------------------------------------ checkpoints
    def _save(self, path, export):
        return _SEQUENTIAL_ENTRY(self, "save", (path, export), _SEQUENTIAL_CONTEXT)

    def save_checkpoint(self, path):
        """Save the model and its full training state to ``path``.

        The file holds the layers, the loss, optimizer and schedule chosen
        with :meth:`compile`, the trained parameters, the optimizer state,
        the loss curve and the epoch and step counters of the row order and
        the optimizer. :meth:`from_checkpoint` restores all of it, and
        ``fit(..., resume=True)`` then continues training exactly where it
        stopped, on any install: a checkpoint written on one GPU vendor (or
        on the CPU) resumes to the same parameters on another.

        Beside it, ``<path>.verify.json`` records this install's report (the
        model's outputs on seeded inputs, by digest), for
        ``python -m mojolearn verify-model <path>`` on another install.

        Parameters
        ----------
        path : str or path-like
            Destination file.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((256, 4), dtype=np.float32)
        >>> y = X @ np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
        >>> model = mojolearn.Sequential().linear(16).relu().linear(1)
        >>> model = model.compile(loss="mse", optimizer="adam", lr=0.01)
        >>> model = model.fit(X, y, epochs=2, batch_size=32, seed=0)
        >>> model.save_checkpoint("model.ckpt")  # doctest: +SKIP
        >>> again = mojolearn.Sequential.from_checkpoint("model.ckpt")  # doctest: +SKIP
        >>> again = again.fit(X, y, epochs=2, resume=True)  # doctest: +SKIP
        """
        return _SEQUENTIAL_ENTRY(self, "save", (path, False), _SEQUENTIAL_CONTEXT)

    def export(self, path):
        """Save the trained model for inference only.

        The file holds the layers and the trained parameters (and the
        classes of a classifier), without the optimizer state.
        :meth:`load` reads it back on any install, GPU or CPU, and
        :meth:`predict` and :meth:`predict_proba` give the same values
        there as here. Beside it, ``<path>.verify.json`` records this
        install's report, for ``python -m mojolearn verify-model <path>`` on
        another install.

        Parameters
        ----------
        path : str or path-like
            Destination file.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((256, 4), dtype=np.float32)
        >>> labels = (X[:, 0] > X[:, 1]).astype(np.int64)
        >>> clf = mojolearn.Sequential().linear(16).relu().linear(2)
        >>> clf = clf.compile(loss="cross_entropy", optimizer="adam", lr=0.01)
        >>> clf = clf.fit(X, labels, epochs=5, batch_size=32, seed=0)
        >>> clf.export("classifier.ckpt")  # doctest: +SKIP
        >>> served = mojolearn.Sequential.load("classifier.ckpt")  # doctest: +SKIP
        >>> proba = served.predict_proba(X)  # doctest: +SKIP
        """
        return _SEQUENTIAL_ENTRY(self, "save", (path, True), _SEQUENTIAL_CONTEXT)

    @classmethod
    def from_checkpoint(cls, path, numeric_mode=None, device=None):
        """Load a model saved with :meth:`save_checkpoint` or :meth:`export`.

        Parameters
        ----------
        path : str or path-like
            A file written by :meth:`save_checkpoint` or :meth:`export`.
        numeric_mode : {'identical', 'fast'} or None, default None
            Numeric mode of the loaded model. None uses the library default.

        Returns
        -------
        Sequential
            The model, ready for :meth:`predict`; from a
            :meth:`save_checkpoint` file also ready for
            ``fit(..., resume=True)``.

        Raises
        ------
        ValueError
            The file is not a complete model checkpoint (wrong format,
            truncated or damaged).
        """
        return _SEQUENTIAL_ENTRY(cls, "load_checkpoint", (path, numeric_mode, device), _SEQUENTIAL_CONTEXT)

    @classmethod
    def load(cls, path, numeric_mode=None, device=None):
        """Load a model saved with :meth:`export` (or :meth:`save_checkpoint`).

        The same as :meth:`from_checkpoint`.

        Examples
        --------
        >>> import mojolearn
        >>> model = mojolearn.Sequential.load("classifier.ckpt")  # doctest: +SKIP
        """
        return _SEQUENTIAL_ENTRY(cls, "load_checkpoint", (path, numeric_mode, device), _SEQUENTIAL_CONTEXT)

    def _targets(self, y, n, n_out, loss):
        return _SEQUENTIAL_ENTRY(self, "targets", (y, n, n_out, loss), _SEQUENTIAL_CONTEXT)

    # ------------------------------------------------------------ prediction
    def _forward(self, X, transform, width=None):
        return _SEQUENTIAL_ENTRY(self, "forward", (X, transform, width), _SEQUENTIAL_CONTEXT)

    def _predict_labels(self, X, dtype="float32"):
        # medimage.predict_labels: a segmentation model's (n_samples, *spatial) int32 label map, the argmax over
        # the class channels on the model's executor (bindings/sequential_execution_pack.mojo
        # sequential_predict_seg_labels_dtype; dtype as predict's); one binding call
        return _SEQUENTIAL_ENTRY(self, "predict_seg_labels", (X, dtype), _SEQUENTIAL_CONTEXT)

    # nn-3d-infer begin
    def sliding_window_inference(self, X, roi_size=None, sw_batch_size=4, overlap=0.25, mode="constant",
                                 sigma_scale=0.125, padding_mode="constant", cval=0.0, roi_weight_map=None,
                                 mirror_axes=None, dtype="float32", *, progress=False, process_fn=None,
                                 buffer_steps=None, with_coord=False, sw_device=None, device=None,
                                 buffer_dim=-1):
        """Predict volumes larger than the model's window, as MONAI's
        ``sliding_window_inference``, optionally with nnU-Net's mirror
        test-time augmentation.

        The fitted model must predict one window: it is built with
        ``input_shape=(channels, *window)`` (1 to 3 spatial axes) and ends
        in a convolution whose output keeps the window's shape, such as a
        model built by :func:`UNet`. Each volume is padded to at least the
        window along every axis, covered by windows that step
        ``int(window * (1 - overlap))`` voxels (the last window of an axis
        ends on the volume's end), each window predicted, weighted by an
        importance map, summed into one volume and divided by the summed
        weights. The sum adds the windows covering a voxel in one fixed
        order, so the result has the same bits on every device.

        Parameters
        ----------
        X : array-like of shape (n_volumes, channels, *volume)
            The volumes, one spatial axis per window axis, C-contiguous.
        roi_size : int, tuple of int or None, default None
            The window; it must equal the model's (None takes it). As in
            MONAI, a None or non-positive component is the volume's size on
            that axis.
        sw_batch_size : int, default 4
            The windows predicted together.
        overlap : float or tuple of float, default 0.25
            The fraction of a window shared with the next one along each
            axis, in [0, 1).
        mode : {'constant', 'gaussian'}, default 'constant'
            The importance map: every voxel 1, or a Gaussian centred on
            the window with standard deviation ``sigma_scale * window``
            along each axis, its smallest weight raised to at least 1e-3.
        sigma_scale : float or tuple of float, default 0.125
            The Gaussian's standard deviation as a fraction of the window.
        padding_mode : {'constant', 'reflect', 'replicate', 'circular'}, default 'constant'
            How a volume smaller than the window is padded.
        cval : float, default 0.0
            The value of ``'constant'`` padding.
        roi_weight_map : array-like of shape window or None, default None
            Your own importance map, used instead of ``mode``'s.
        mirror_axes : int, tuple of int or None, default None
            Spatial axes (0 for the first) to mirror for test-time
            augmentation: each window is also predicted flipped along
            every non-empty subset of these axes, each prediction flipped
            back, and the predictions averaged before blending.
        dtype : {'float32', 'float16'}, default 'float32'
            The precision of the run. With ``'float16'`` (or ``'half'``)
            every window is predicted as :meth:`predict` does with
            ``dtype='float16'`` (the float16 weights made once and kept);
            the importance map, the mirror sum, the blend and the division
            stay float32, and the blended result is rounded to float16 once.
            The accepted values are ``'float32'``, ``'float16'`` and
            ``'half'``; ``'bfloat16'`` and any other value are refused. As
            for :meth:`predict`, the weights are kept with the model and
            ``params_`` is read-only from the first predict on.
        progress, process_fn, buffer_steps, with_coord, sw_device, device
            MONAI's options that need Python inside the run or a second
            device; only their defaults are accepted.
        buffer_dim : int, default -1
            MONAI's buffering axis; it is read only with ``buffer_steps``,
            which is refused, so any integer has no effect.

        Returns
        -------
        ndarray of float32, shape (n_volumes, out_channels, *volume)
            The blended model outputs (logits for a segmentation model);
            float16 values with ``dtype='float16'``.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> model = mojolearn.UNet(1, 2, (16, 16), depth=1, base_channels=4)
        >>> model = model.compile(loss="dice_ce", optimizer="adam", lr=1e-3)
        >>> X = np.random.default_rng(0).random((4, 1, 16, 16), dtype=np.float32)
        >>> masks = np.zeros((4, 2, 16, 16), dtype=np.float32)
        >>> masks[:, 0] = 1.0
        >>> model = model.fit(X, masks, epochs=1, batch_size=4, seed=0)
        >>> volume = np.random.default_rng(1).random((1, 1, 40, 24), dtype=np.float32)
        >>> logits = model.sliding_window_inference(volume, overlap=0.5, mode="gaussian", mirror_axes=(0, 1))
        >>> logits.shape
        (1, 2, 40, 24)
        """
        return _SEQUENTIAL_ENTRY(self, "sliding_window", (X, roi_size, sw_batch_size, overlap, mode, sigma_scale, padding_mode, cval, roi_weight_map, mirror_axes, dtype, progress, process_fn, buffer_steps, with_coord, sw_device, device, buffer_dim), _SEQUENTIAL_CONTEXT)
    # nn-3d-infer end

    def vendor_used(self):
        """The accelerator API of the compiled binary this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model, otherwise this
            installation's vendor (``'metal'``, ``'cuda'``, ``'hip'`` or
            ``'cpu'``).
        """
        return _SEQUENTIAL_ENTRY(self, "vendor_used", (), _SEQUENTIAL_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this model runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            model uses, not from the argument it was given.
        """
        return _SEQUENTIAL_ENTRY(self, "numeric_mode_used", (), _SEQUENTIAL_CONTEXT)

    # `model.check(X)` (`_mode.CheckMixin`) answers X with this fitted model
    # on the GPU and on the CPU in one process. The two hooks below are what
    # the check needs from a class without `get_params` (`_check_both.on_device`);
    # only the check calls them, never fit or predict.
    _mojolearn_device = True

    def _mojolearn_device_twin(self, device):
        # glue (check only): the same unfitted model on `device`: the
        # constructor's arguments, then the layer list and the compile
        # options as the constructor's caller built them. The lists are the
        # twin's own, so adding a layer to one model never reaches the other.
        fields = object.__getattribute__(self, "__dict__")
        twin = type(self)(fields.get("numeric_mode"), input_shape=fields.get("input_shape"), device=device)
        target = object.__getattribute__(twin, "__dict__")
        for name in ("_layers", "_options"):  # glue: two description fields, not data
            value = fields.get(name)
            target[name] = type(value)(value) if type(value) in (list, dict) else value
        return twin

    def _mojolearn_device_state(self, twin, device):
        # glue (check only): hand the fitted state to the twin in memory. It
        # is every field but the three constructor arguments and the two
        # description fields the twin already holds: host arrays and scalars
        # (the parameters, the fit metadata, the optimizer state), shared,
        # not copied. The device route is not a field: the twin resolves its
        # own at its first operation. (Lane p090n-resident: read after the
        # training session's last steps are written back.)
        fields = _SEQUENTIAL_ENTRY(self, "settled_state", (), _SEQUENTIAL_CONTEXT)
        target = object.__getattribute__(twin, "__dict__")
        for name, value in fields.items():  # glue: over the model's fields, not data
            if name not in ("numeric_mode", "device", "input_shape", "_layers", "_options"):
                target[name] = value

    def predict(self, X, lengths=None, dtype="float32", graph=None):
        """Predict with the fitted model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs: a bool, integer, float16, float32 or float64 array in
            any memory layout, used as float32.
        lengths : array-like of int of shape (n_samples,) or None, default None
            For models with recurrent layers (:meth:`lstm`, :meth:`gru`,
            :meth:`rnn`): each sample's number of valid steps, as in
            :meth:`fit`. None treats every step as valid.
        graph : array of int of shape (2, edges), tuple or None, default None
            For models with graph layers: the graph, as in :meth:`fit`.
        dtype : {'float32', 'float16'}, default 'float32'
            The precision of the run. ``'float16'`` (or ``'half'``) predicts
            as under ``torch.autocast(dtype=torch.float16)``: convolutions,
            transposed convolutions, linear layers and PReLU take float16
            inputs and weights, sum their products in float32 and round
            each output to float16 once; softmax, log-softmax, layer norm,
            group norm and softplus compute and return float32; every
            other layer (batch and instance norm, the activations, pools,
            padding, upsampling, flip) works in its input's precision;
            residual additions, multiplications and concatenations are
            float16 only when all their inputs are. Norm statistics and
            parameters stay float32, and values beyond the float16 range
            (65504) become infinite. In ``identical`` mode the result has
            the same bits on Apple, NVIDIA and AMD GPUs and on the CPU.
            Embedding, attention, recurrent and state-space layers have no
            float16 form here. The accepted values are ``'float32'``,
            ``'float16'`` and ``'half'``; ``'bfloat16'`` and any other value
            are refused.

        Returns
        -------
        ndarray
            The model outputs, (n_samples,) or (n_samples, n_outputs) in the
            shape ``y`` had at fit; for ``cross_entropy``, ``nll`` and
            ``bce_with_logits`` models, the predicted class labels
            (n_samples,). With ``dtype='float16'`` the outputs are float32
            arrays holding float16 values exactly, so
            ``.astype(numpy.float16)`` loses nothing.

        Notes
        -----
        The weights are prepared once and kept with the model on its
        device (the float16 weights rounded once), not copied on every
        call. From the first predict on, ``params_`` is read-only, so the
        kept weights cannot go stale: change them with :meth:`fit`,
        :meth:`load_state_dict` or by assigning a new ``params_`` array.

        Examples
        --------
        >>> import numpy as np
        >>> import mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((64, 1, 8, 8), dtype=np.float32)
        >>> masks = (X > 0.5).astype(np.float32)
        >>> net = mojolearn.UNet(1, 1, 8, depth=1, base_channels=4)
        >>> net = net.compile(loss="dice_ce", optimizer="adam", lr=0.01)
        >>> net = net.fit(X.reshape(64, -1), masks.reshape(64, -1), epochs=2, batch_size=16, seed=0)
        >>> logits = net.predict(X.reshape(64, -1), dtype="float16")
        """
        return _SEQUENTIAL_ENTRY(self, "predict", (X, lengths, dtype, graph), _SEQUENTIAL_CONTEXT)

    def predict_proba(self, X, lengths=None, dtype="float32", graph=None):
        """Class probabilities of a ``cross_entropy``, ``nll`` or ``bce_with_logits`` model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs: a bool, integer, float16, float32 or float64 array in
            any memory layout, used as float32.
        lengths : array-like of int of shape (n_samples,) or None, default None
            For models with recurrent layers (:meth:`lstm`, :meth:`gru`,
            :meth:`rnn`): each sample's number of valid steps, from 1 to the
            padded length of the sequence axis. Steps past a sample's length
            are padding: their values are ignored, they do not change the
            recurrent state, and the recurrent layers' outputs there repeat
            the state at the sample's last valid step, so the last step holds
            each sample's final state. None treats every step as valid.
        graph : array of int of shape (2, edges), tuple or None, default None
            For models with graph layers: the graph, as in :meth:`fit`.
        dtype : {'float32', 'float16'}, default 'float32'
            The precision of the run, as for :meth:`predict`. With
            ``'float16'`` the softmax of a ``cross_entropy`` model is float32
            (autocast's float32 list); the sigmoid of a ``bce_with_logits``
            model whose last layer gives float16 and its complement
            ``1 - p`` are float16 values. The accepted values are
            ``'float32'``, ``'float16'`` and ``'half'``; ``'bfloat16'`` and
            any other value are refused.

        Returns
        -------
        ndarray of float32, shape (n_samples, n_classes)
            Each row sums to one; columns follow ``classes_``.

        Notes
        -----
        As for :meth:`predict`, the weights are kept with the model and
        ``params_`` is read-only from the first predict on.
        """
        return _SEQUENTIAL_ENTRY(self, "predict_proba", (X, lengths, dtype, graph), _SEQUENTIAL_CONTEXT)


# Package-import ABI connection. No model operation calls this setup again.
from ._native_runtime_sequential_bridge import connect as _connect_sequential_owner
_SEQUENTIAL_NO_KEYWORDS = {}
_SEQUENTIAL_CONTEXT = {
    "integer": np.integer, "layer_codes": _LAYER, "loss_codes": _LOSS,
    "optimizer_codes": _OPT, "schedule_codes": _SCHED,
    "reduction_codes": _REDUCTION,  # nn-losses
    # layer_names[code]: the name `model.layers` reports for each layer code (tools/block_tables_check.py checks
    # it against every LAYER_ code). 21..31 are not codes; 68..71 were never assigned (model_blocks
    # BLOCK_UNUSED_FIRST..BLOCK_UNUSED_LAST) and stay empty.
    "layer_names": ("", "linear", "relu", "sigmoid", "tanh", "softmax",
                    "layer_norm", "dropout", "residual", "reshape", "permute",
                    "flatten", "conv2d", "max_pool2d", "avg_pool2d", "conv1d", "max_pool1d",
                    "avg_pool1d", "adaptive_avg_pool1d", "branch", "concat",
                    "", "", "", "", "", "", "", "", "", "", "",                                  # 21..31
                    "silu", "gelu", "softplus", "rms_norm",                                       # 32..35
                    "rotary", "multiply", "narrow", "embedding", "attention", "recurrent",        # 36..41
                    "selective_scan", "ssd_scan", "trapezoid_scan", "lm_head", "batch_norm",      # 42..46
                    "identity", "leaky_relu", "elu", "prelu", "mish", "hardswish",                # 47..52 nn-activations
                    "hardsigmoid",                                                                # 53
                    "group_norm", "instance_norm",                                                # 54..55 nn-norms
                    "conv_transpose1d", "conv_transpose2d", "adaptive_avg_pool2d",                # 56..58 nn-conv
                    "adaptive_max_pool2d", "adaptive_max_pool1d", "global_max_pool",              # 59..61
                    "constant_pad", "reflection_pad", "replication_pad", "upsample",              # 62..65
                    "pixel_shuffle",                                                              # 66
                    "multihead_attention",                                                        # 67 nn-attention
                    "", "", "", "",                                                               # 68..71 unused
                    "positional_encoding",                                                        # 72 nn-attention
                    "conv3d", "max_pool3d", "avg_pool3d", "adaptive_avg_pool3d",                  # 73..76 nn-conv3d
                    "log_softmax", "projected_lstm",                                              # 77..78
                    "conv_transpose3d", "upsample3d",                                             # 79..80 nn-layers-3d
                    "flip",                                                                       # 81 nn-3d-infer
                    "afno2d",                                                                     # 82 fft-3
                    "relu6", "hardtanh", "selu", "celu", "softsign", "tanhshrink",                # 83..88 nn-extra
                    "logsigmoid", "hardshrink", "softshrink", "threshold", "softmin", "glu",      # 89..94
                    "mamba1_block", "mamba2_block", "mamba3_block", "transformer_block",          # 95..98 p090n-blocks
                    "moe",                                                                        # 99 p090n-kinds2
                    "gcn_conv", "sage_conv", "gat_conv", "gin_conv", "spectral_conv1d",           # 100..104
                    ),
}
# nn-conv3d begin
# layer_names is read by code (bindings/sequential_description_pack.mojo sequential_layers subscripts it), so
# the 3-D layers' names join it as a mapping, whatever form the other lanes left it in
_names = _SEQUENTIAL_CONTEXT["layer_names"]
_names = dict(_names) if isinstance(_names, dict) else dict(enumerate(_names))
_names.update({73: "conv3d", 74: "max_pool3d", 75: "avg_pool3d", 76: "adaptive_avg_pool3d"})
_names.update({79: "conv_transpose3d", 80: "upsample3d"})  # nn-layers-3d
_names.update({81: "flip"})  # nn-3d-infer
_names.update({82: "afno2d"})  # fft-3
_names.update({95: "mamba1_block", 96: "mamba2_block", 97: "mamba3_block", 98: "transformer_block"})  # p090n-blocks
_names.update({99: "moe"})  # p090n-kinds2
_names.update({100: "gcn_conv", 101: "sage_conv", 102: "gat_conv", 103: "gin_conv", 104: "spectral_conv1d"})  # nf-leftovers-2
_SEQUENTIAL_CONTEXT["layer_names"] = _names
del _names
# nn-conv3d end




def _connect_sequential_bindings():
    # ABI connection at module import only; no Sequential operation calls it.
    from types import BuiltinFunctionType, ModuleType
    from collections import OrderedDict, defaultdict
    from pathlib import PosixPath, PurePosixPath
    import ctypes
    import mmap
    import sys
    from array import array
    from ._array import Array, SUPPORTED_DTYPES, _ARRAY_CONTEXT
    from ._version import __version__
    selected = _backend.default_mode()
    entries = {}
    names = ("x_sequence_vendor", "x_sequence_numeric_mode", "model_native_api_v1", "model_n_params", "model_fit", "model_predict", "model_labels", "model_gather_labels", "model_predict_labels", "model_fit_labels", "model_import_params", "model_save_checkpoint", "model_load_checkpoint", "model_checkpoint_info", "verify_digest", "verify_file_sha256", "verify_model_info", "verify_fill")

    def connected(module):
        # glue: resolve existing compiled ABI symbols at import
        symbols = {}
        for name in names:  # glue: resolve existing compiled ABI symbols at import
            entry = getattr(module, name)
            if not isinstance(entry, BuiltinFunctionType):
                raise TypeError(f"Sequential requires a compiled {name}")
            symbols[name] = entry
        return symbols

    errors = (ImportError, AttributeError, ValueError, RuntimeError)
    for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: connect native modes at package import
        try:
            entries[mode] = connected(_backend.binding("_mojolearn_x_sequence", mode))
        except errors as error:
            entries[mode] = type(error).__name__ + ": " + str(error)
    # The CPU table of `device="cpu"`, connected once here beside the device
    # table (bindings/sequential_route_door.mojo resolves a model against one
    # of the two, once per model). In a CPU-only process the selected table
    # already is the CPU table and nothing more is loaded. A host binary that
    # is not built is kept as its refusal text, said when a `device="cpu"`
    # model first runs.
    cpu_entries = None
    if _backend.vendor() != "cpu":
        try:
            cpu = connected(_backend.load_host_module("_mojolearn_x_sequence_host"))  # import-time: the CPU table of device="cpu"
        except errors + (TypeError, OSError) as error:
            cpu = type(error).__name__ + ": " + str(error)
        cpu_entries = {"identical": cpu}
    class_dtypes = {key: np.dtype(value) for key, value in _CLASS_DTYPE.items()}  # glue: connect checkpoint dtype classes once at package import
    numeric_dtypes = {("uifb"[kind], size): dtype for (kind, size), dtype in class_dtypes.items()}  # glue: connect native numeric dtype metadata once at package import
    buffer_codes = {("b", 1): "b", ("i", 1): "b", ("i", 2): "h", ("i", 4): "i", ("i", 8): "q", ("u", 1): "B", ("u", 2): "H", ("u", 4): "I", ("u", 8): "Q", ("f", 2): "H", ("f", 4): "f", ("f", 8): "d"}
    scalar_types = tuple(dtype.type for dtype in class_dtypes.values())  # glue: connect exact native scalar types once at package import
    integer_types = (int,) + tuple(dtype.type for (kind, _), dtype in class_dtypes.items() if kind in (0, 1))  # glue: connect exact native integer types once at package import
    array_fields = {name: vars(Array)[name].__get__ for name in ("_mv", "shape", "dtype", "order")}  # glue: retain native slot descriptors once at package import
    array_storage_slots = _ARRAY_CONTEXT["from_buffer_slots"]  # glue: reuse the complete native storage descriptor inventory retained at import
    return {
        "array_storage_slots": array_storage_slots, "array_storage_dtypes": SUPPORTED_DTYPES,
        # the carrier a public fitted view's ndarray is based on (bindings/native_array_view_pack.mojo `_pinned_ndarray`)
        "array_interface_class": _ARRAY_CONTEXT["interface_class"],
        "sequential_class": Sequential, "module_type": ModuleType, "modules": sys.modules,
        "mapping_types": (dict, OrderedDict, defaultdict), "scalar_types": scalar_types, "integer_types": integer_types,
        "native_bytes_type": bytes, "native_bytearray_type": bytearray,
        "defaultdict_class": defaultdict, "native_default_factories": (list, tuple, dict, OrderedDict, defaultdict, bool, int, float, str, bytes, bytearray),
        "native_value_types": (type(None), str, bytes, bytearray, bool, int, float, range, np.ndarray, Array, array, PosixPath, PurePosixPath, type(iter([])), type(iter(())), type(iter(range(0))), type(reversed([]))),
        "buffer_owner_types": (type(None), bytes, bytearray, array, np.ndarray, mmap.mmap), "ctypes_array_base": ctypes.Array, "array_fields": array_fields,
        "model_fields": ("numeric_mode", "device", "input_shape", "_layers", "_options", "params_", "n_features_in_", "n_outputs_", "_sample_shape", "n_iter_", "loss_curve_", "_fit_state", "_imported", "_fit_loss", "_target", "_fit_batch", "_fit_shuffle", "_y_1d", "classes_", "optimizer_m_", "optimizer_v_", "optimizer_w_", "_curve", "validation_loss_curve_", "epochs_run_", "best_epoch_"),
        "numeric_dtypes": numeric_dtypes, "buffer_codes": buffer_codes, "scalar_type": np.generic,
        "version": __version__, "uname": os.uname, "class_dtypes": class_dtypes,
        "loss_names": ("mse", "cross_entropy", "bce_with_logits", "huber", "token_cross_entropy",
                       "l1", "smooth_l1", "nll", "kl_div",  # nn-losses: l1 .. kl_div
                       "ctc",  # nn-losses-2
                       "dice", "dice_ce",  # nn-unet-2
                       "bce", "poisson_nll", "soft_margin", "multilabel_soft_margin", "hinge_embedding",  # p090n-optim
                       "multi_margin"),  # p090n-loss2
        "bindings": entries, "sequential_cpu_bindings": cpu_entries,
        "backend_fields": vars(_backend), "vendor": _backend.vendor(),
        "ndarray": np.ndarray, "array_type": array, "array_class": Array,
        "float_types": (float, np.floating), "int_types": (int, np.integer),
        "bool_types": (bool, np.bool_), "int64_min": -(2 ** 63),
        "int64_max": 2 ** 63 - 1, "uint64_max": 2 ** 64 - 1,
        "float32": np.dtype("f4"), "float64": np.dtype("f8"),
        "int32": np.dtype("i4"), "int64": np.dtype("i8"),
        "uint64": np.dtype("u8"), "bool": np.dtype("?"),
    }


_SEQUENTIAL_CONTEXT.update(_connect_sequential_bindings())
_SEQUENTIAL_ENTRY = _connect_sequential_owner(_SEQUENTIAL_CONTEXT)
_SEQUENTIAL_ENTRY(None, "initialize", (), _SEQUENTIAL_CONTEXT)
