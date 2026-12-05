# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CNNClassifier over the compiled layer owner (bindings/xcnn_classifier_native_door.mojo).

Moved whole out of `_expansion_cnn.py` (lane py-algo-b3, 2026-11-28); `_expansion_cnn` and
`mojolearn.CNNClassifier` still name this class.
"""
from . import _device_table, _native_xcnn_bridge
# `check(X)` (the GPU-versus-CPU check as a call): the one shared method every
# other estimator inherits through _mode.PublicOutputsMixin. _mode is core
# (loaded with the package), so this import loads nothing new.
from ._mode import CheckMixin as _CheckMixin
from ._cnn_common import _Layer, _XCNN, _XCNN_CONTEXT
# glue: the classifier's compiled owner builds its Conv2d / ReLU / MaxPool2d /
# Linear layers from the layer classes the layer module enters in the owner's
# context (`xcnn_conv2d_class`, `xcnn_relu_class`, `xcnn_linear_class`,
# `xcnn_maxpool_class`, ...), so that module is connected first.
from . import _cnn_layers  # noqa: F401

__all__ = ["CNNClassifier"]


# integ-w3: _adam_hyper / _adam_hyper_block deleted (no caller; they called the binding's
# x_cnn_adam_hyper_d, which lane x8-cnn-on-executor deleted with the hand epoch).


# TOMBSTONE: _PREDICT_ROWS, _LEGACY_STEP and _EPOCH_ENTRY (MOJOLEARN_XCNN_PY_STEPS), the measurement arms of the deleted hand CNN epoch, deleted 2026-11-09 by lane/x8-cnn-on-executor; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/X8_CNN_HAND_EPOCH.patch


class CNNClassifier(_Layer, _CheckMixin):
    """A small convolutional image classifier with the scikit-learn interface.

    For each entry of ``conv_channels``, a convolution (``kernel_size``, with
    'same' zero padding for odd kernels), ReLU and max pooling
    (``pool_size``; skipped once the map is smaller than the window), then
    one linear layer to the classes, trained with the mean softmax cross
    entropy. The whole fit runs as one compiled program on the GPU (or the
    CPU). X is ``(n, C*H*W)`` rows with ``input_shape=(C, H, W)``, or
    ``(n, C, H, W)``.

    Parameters
    ----------
    input_shape : (int, int, int)
        ``(C, H, W)`` of each image.
    conv_channels : tuple of int, default (8,)
        Output channels of each convolution block.
    kernel_size : int, default 3
    pool_size : int, default 2
    learning_rate : float, default 0.01
    momentum, dampening, nesterov : default 0.9, 0.0, False
        ``torch.optim.SGD``'s, for ``optimizer='sgd'``.
    betas, eps : default (0.9, 0.999), 1e-8
        ``torch.optim.Adam``'s, for ``optimizer='adam'`` or ``'adamw'``.
    weight_decay : float, default 0.0
    batch_size : int, default 32
    max_iter : int, default 10
        Epochs.
    shuffle : bool, default True
    random_state : int, default 0
    numeric_mode : {'identical', 'fast'} or None, default None
        None uses the process default.
    optimizer : {'sgd', 'adam', 'adamw'}, default 'sgd'
    device : {None, 'gpu', 'cpu'}, default None
        None runs on this installation's device.

    Attributes
    ----------
    losses_ : sequence of float
        The loss of every minibatch of the last fit.
    loss_curve_ : sequence of float
        The mean loss of every epoch.
    fit_loop_ : tuple of (int, float)
        The number of epochs the last fit ran and the time in milliseconds
        its epoch loop took, from the start of the first epoch to the end of
        the last.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((64, 1, 8, 8), dtype=np.float32)
    >>> y = (X[:, 0, :4].mean(axis=(1, 2)) > 0.5).astype(np.int64)
    >>> clf = mojolearn.CNNClassifier((1, 8, 8), conv_channels=(4,), max_iter=2).fit(X, y)
    >>> labels = clf.predict(X[:5])
    """

    # The member ABI (core/member_abi.mojo): family 21 (Cnn), kind 0.
    _mojolearn_member = (21, 0)

    def __init__(self, input_shape, conv_channels=(8,), kernel_size=3, pool_size=2, learning_rate=0.01,
                 momentum=0.9, weight_decay=0.0, batch_size=32, max_iter=10, shuffle=True, random_state=0,
                 numeric_mode=None, optimizer="sgd", dampening=0.0, nesterov=False, betas=(0.9, 0.999), eps=1e-8, device=None):
        return _XCNN(self, "cnnclf_init", (input_shape, conv_channels, kernel_size, pool_size, learning_rate, momentum, weight_decay, batch_size, max_iter, shuffle, random_state, numeric_mode, optimizer, dampening, nesterov, betas, eps, device), _XCNN_CONTEXT)

    # `model.check` (mojolearn/_check_both.py `on_device`): the classifier
    # has no `get_params`, so it builds its own unfitted twin from the
    # settings its constructor stored, and its fitted state is handed over
    # natively (the layer stack built again on the twin's device around the
    # same learned arrays). Check tooling; no operation calls these.
    def _mojolearn_device_twin(self, device):
        f = vars(self)
        return CNNClassifier(
            f["input_shape"], conv_channels=f["conv_channels"], kernel_size=f["kernel_size"],
            pool_size=f["pool_size"], learning_rate=f["learning_rate"], momentum=f["momentum"],
            weight_decay=f["weight_decay"], batch_size=f["batch_size"], max_iter=f["max_iter"],
            shuffle=f["shuffle"], random_state=f["random_state"], numeric_mode=f["numeric_mode"],
            optimizer=f["optimizer"], dampening=f["dampening"], nesterov=f["nesterov"], betas=f["betas"],
            eps=f["eps"], device=device)

    def _mojolearn_device_state(self, twin, device):
        return _XCNN(twin, "cnnclf_adopt", (self,), _XCNN_CONTEXT)

    def fit(self, X, y):
        """Train the classifier on images X and labels y; returns self."""
        # the labels, the layers and every epoch in one native call
        # (bindings/xcnn_classifier_native_door.mojo -> the x_sequence program door)
        return _XCNN(self, "cnnclf_fit", (X, y), _XCNN_CONTEXT)

    def predict_proba(self, X):
        return _XCNN(self, "cnnclf_predict_proba", (X,), _XCNN_CONTEXT)

    def predict(self, X):
        return _XCNN(self, "cnnclf_predict", (X,), _XCNN_CONTEXT)

    def weights(self):
        """Every trained array, in layer order: [w0, b0, w1, b1, ...]."""
        return _XCNN(self, "cnnclf_weights", (), _XCNN_CONTEXT)

    def vendor_used(self):
        """The backend this classifier runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary its next operation uses.
        """
        return _XCNN(self, "cnnclf_vendor_used", (), _XCNN_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this classifier runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            classifier uses, not from the argument it was given.
        """
        return _XCNN(self, "cnnclf_numeric_mode_used", (), _XCNN_CONTEXT)


# glue: this class's row of the device="cpu" answer (`_device_table.answer`),
# once at import, into the owner's one table (lane py-algo-b3).
_native_xcnn_bridge.register(xcnn_device_cpu={cls: _device_table.answer(cls) for cls in (CNNClassifier,)})


