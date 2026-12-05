# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IncrementalPCA and the import-time connection of its native owner (bindings/ipca_native_door.mojo).

Moved whole out of `_expansion_decomp.py` (lane py-algo-b3, 2026-11-28); `_expansion_decomp` and
`mojolearn.IncrementalPCA` still name this class.
"""
from ._decomp_common import _Base, _DeviceDoor, _DEVICE_DOORS
from ._feature_names import names_rule, PREFIXED

__all__ = ["IncrementalPCA"]


# ================================================================ IncrementalPCA
# Every public IncrementalPCA operation is one call into the compiled owner
# (bindings/ipca_native_door.mojo, drivers x_decomp/ipca_owner.mojo).
# Reference: scikit-learn `decomposition/_incremental_pca.py`, `partial_fit`;
# the running mean and variance are `utils/extmath.py::_incremental_mean_and_var`.
# Each batch's SVD is the thin SVD of the stacked matrix sklearn builds,
# computed as the eigendecomposition of its d x d Gram matrix (the Jacobi
# eigh of decomposition/, device or host), then sklearn's `svd_flip` with
# `u_based_decision=False`.
class IncrementalPCA(_DeviceDoor, _Base):
    """Incremental principal component analysis, fitted batch by batch.

    Follows scikit-learn's ``IncrementalPCA``: the mean, variance and
    components are updated one batch at a time, so a dataset larger than
    memory can be fitted through ``partial_fit``. Component signs follow
    scikit-learn's ``svd_flip`` on the rows of the components. A
    ``scipy.sparse`` input is densified one batch at a time in ``fit`` and
    whole in ``partial_fit`` and ``transform``.

    Parameters
    ----------
    n_components : int or None, default None
        Number of components to keep. None keeps ``n_features`` (or, in a
        later ``partial_fit``, the number already fitted). Must be between 1
        and ``n_features`` and at most the number of rows in each batch.
    whiten : bool, default False
        Divide the projected data by the square root of each component's
        explained variance.
    copy : bool, default True
        Accepted for scikit-learn compatibility; the input is never modified.
    batch_size : int or None, default None
        Rows per batch in ``fit``. None uses ``5 * n_features``.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Principal axes, sorted by decreasing explained variance.
    explained_variance_ : ndarray of shape (n_components,)
    explained_variance_ratio_ : ndarray of shape (n_components,)
    singular_values_ : ndarray of shape (n_components,)
    mean_ : ndarray of shape (n_features,)
    var_ : ndarray of shape (n_features,)
    noise_variance_ : float
    n_components_ : int
    n_samples_seen_ : int
    n_features_in_ : int
    batch_size_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> model = mojolearn.IncrementalPCA(n_components=3, batch_size=200).fit(X)
    >>> model.transform(X).shape
    (1000, 3)
    """
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _mojolearn_native_public = True

    _device_door = "ipca"
    _parameters = ("n_components", "whiten", "copy", "batch_size", "numeric_mode", "device")
    #: The member ABI mark (family 32 XDecomp, kind 0): model selection and
    #: the meta-estimators run this class through its native member entry
    #: (core/xdecomp_member.mojo).
    _mojolearn_member = (32, 0)


    def __init__(self, n_components=None, *, whiten=False, copy=True, batch_size=None, numeric_mode=None,
                 device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.whiten, self.copy = n_components, whiten, copy
        self.batch_size, self.numeric_mode, self.device = batch_size, numeric_mode, device

    def fit(self, X, y=None):
        """Fit the model on X in batches of ``batch_size`` rows.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data. Any earlier fit is discarded.
        y : ignored

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If X is empty or ``n_components`` is out of range.
        """
        return _IPCA_CALL(self, "fit", (X,), _IPCA_CONTEXT)

    def partial_fit(self, X, y=None):
        """Update the model with one more batch.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The batch. ``n_features`` must match earlier batches and
            ``n_samples`` must be at least ``n_components``.
        y : ignored

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If the number of features changed or ``n_components`` is out of
            range for this batch.
        """
        return _IPCA_CALL(self, "partial_fit", (X,), _IPCA_CONTEXT)

    #: Output names `incrementalpca0`, ..., scikit-learn's (bindings/feature_names_pack.mojo); with it the
    #: class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "components_", 0)

    def transform(self, X):
        """Project X onto the fitted components.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If X has a different number of features than the fitted data.
        """
        return _IPCA_CALL(self, "transform", (X,), _IPCA_CONTEXT)

    def fit_transform(self, X, y=None):
        """Fit to X, then return ``transform(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _IPCA_CALL(self, "fit_transform", (X,), _IPCA_CONTEXT)

    def inverse_transform(self, X):
        """Map projected data back to the original feature space.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)

        Returns
        -------
        ndarray of shape (n_samples, n_features), float32
        """
        return _IPCA_CALL(self, "inverse_transform", (X,), _IPCA_CONTEXT)


# The compiled IncrementalPCA owner, connected once at import.
from . import _native_ipca_bridge  # noqa: E402
_IPCA_CALL, _IPCA_CONTEXT = _native_ipca_bridge.connect_public(IncrementalPCA)
# glue: this class's `device=` door (`_decomp_common._DEVICE_DOORS`), once at import
_DEVICE_DOORS["ipca"] = (_IPCA_CALL, _IPCA_CONTEXT)
