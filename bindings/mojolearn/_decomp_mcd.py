# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MinCovDet, EllipticEnvelope and the import-time connection of their native owner
(bindings/mcd_native_door.mojo).

Moved whole out of `_expansion_decomp.py` (lane py-algo-b3, 2026-11-28); `_expansion_decomp`,
`mojolearn.covariance` and `mojolearn.<name>` still name these classes.
"""
from ._decomp_common import _Base, _DeviceDoor, _DEVICE_DOORS, available_if

__all__ = ["MinCovDet", "EllipticEnvelope"]


# ================================================================ robust covariance
# Reference: scikit-learn `covariance/_robust_covariance.py`:
# `c_step`/`_c_step`, `select_candidates`, `fast_mcd`, `MinCovDet.fit`,
# `correct_covariance`, `reweight_covariance`. The random subsets are
# Philox permutations (a sort of counter draws, ties to the lower index)
# and every argsort breaks ties by index. chi2 quantiles by bisection of
# the incomplete gamma; one feature takes sklearn's 1-D shortcut.
class MinCovDet(_DeviceDoor, _Base):
    """Minimum covariance determinant: a robust covariance estimator.

    Follows scikit-learn's ``MinCovDet`` (FastMCD), including the
    consistency correction and the reweighting step. Random subsets come
    from mojolearn's own generator and ties are broken by row index, so
    results can differ from scikit-learn's for the same seed.

    Parameters
    ----------
    store_precision : bool, default True
        Store ``precision_``; when False it is None.
    assume_centered : bool, default False
        Treat the data as centered (location fixed at zero).
    support_fraction : float or None, default None
        Fraction of points in the raw support. None uses
        ``ceil((n_samples + n_features + 1) / 2)`` points.
    random_state : int or None, default None
        Seed for the random subsets; None means 0.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    location_ : ndarray of shape (n_features,)
        Robust location (reweighted).
    covariance_ : ndarray of shape (n_features, n_features)
        Robust covariance (reweighted).
    precision_ : ndarray of shape (n_features, n_features) or None
    support_ : ndarray of shape (n_samples,), uint8
        1 for points used in the reweighted estimate.
    raw_location_ : ndarray of shape (n_features,)
    raw_covariance_ : ndarray of shape (n_features, n_features)
    raw_support_ : ndarray of shape (n_samples,), uint8
    dist_ : ndarray of shape (n_samples,)
        Squared Mahalanobis distances of the training points.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).normal(size=(500, 3)).astype(np.float32)
    >>> mcd = mojolearn.MinCovDet(random_state=0).fit(X)
    >>> d = mcd.mahalanobis(X)
    """
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _device_door = "mcd"

    _mojolearn_native_public = True

    _parameters = ("store_precision", "assume_centered", "support_fraction", "random_state", "numeric_mode", "device")

    #: The member ABI mark (family 32 XDecomp, kind 14, EllipticEnvelope's kind without the envelope: no
    #: contamination field, so its contamination word is 0; core/xdecomp_member.mojo): fit, export and import
    #: only (no predict). RFE fits it and reads precision_ / location_ / covariance_ as importance_getter.
    _mojolearn_member = (32, 14)

    def __init__(self, *, store_precision=True, assume_centered=False, support_fraction=None, random_state=None,
                 numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.store_precision, self.assume_centered = store_precision, assume_centered
        self.support_fraction, self.random_state, self.numeric_mode = support_fraction, random_state, numeric_mode
        self.device = device

    # Every operation is one call into the native MinCovDet owner
    # (bindings/mcd_native_door.mojo). A covariance estimator has no transform,
    # so it has no fit_transform either (scikit-learn's TransformerMixin).
    @available_if(lambda self: hasattr(self, "transform"))
    def fit_transform(self, X, y=None):
        """Not available: this estimator has no ``transform``."""
        raise AttributeError(f"'{type(self).__name__}' object has no attribute 'fit_transform'")

    def fit(self, X, y=None):
        """Fit the robust location and covariance.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        return _MCD_CALL(self, "fit", (X,), _MCD_CONTEXT)

    def mahalanobis(self, X):
        """Return squared Mahalanobis distances under the fitted model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples,), float32

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _MCD_CALL(self, "mahalanobis", (X,), _MCD_CONTEXT)

    def get_precision(self):
        """Return the precision matrix (pseudo-inverse of ``covariance_``).

        Available even when ``store_precision=False``.

        Returns
        -------
        ndarray of shape (n_features, n_features), float32
        """
        return _MCD_CALL(self, "get_precision", (), _MCD_CONTEXT)

    def score(self, X, y=None):
        """Return the Gaussian log-likelihood of X under the fitted model.

        As scikit-learn's ``EmpiricalCovariance.score``: uses X's empirical
        covariance around ``location_`` and the fitted precision.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        float
        """
        return _MCD_CALL(self, "score", (X,), _MCD_CONTEXT)


class EllipticEnvelope(MinCovDet):
    """Outlier detection for Gaussian-distributed data.

    Follows scikit-learn's ``EllipticEnvelope``: fits a :class:`MinCovDet`
    and sets ``offset_`` at the ``contamination`` percentile of the negated
    training distances, so that about that fraction of training points is
    labeled an outlier.

    Parameters
    ----------
    store_precision : bool, default True
        Store ``precision_``.
    assume_centered : bool, default False
        Treat the data as centered.
    support_fraction : float or None, default None
        Fraction of points in the raw support; see :class:`MinCovDet`.
    contamination : float, default 0.1
        Expected fraction of outliers, in (0, 0.5].
    random_state : int or None, default None
        Seed for the random subsets; None means 0.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    offset_ : float
        Threshold on the decision function.
    location_, covariance_, precision_, support_, dist_, n_features_in_
        As in :class:`MinCovDet`.

    Raises
    ------
    ValueError
        If ``contamination`` is not in (0, 0.5].

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).normal(size=(500, 3)).astype(np.float32)
    >>> labels = mojolearn.EllipticEnvelope(contamination=0.05, random_state=0).fit(X).predict(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "outlier_detector"
    _parameters = ("store_precision", "assume_centered", "support_fraction", "contamination", "random_state",
                   "numeric_mode", "device")

    #: The member ABI mark (family 32 XDecomp, kind 14; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 14)

    def __init__(self, *, store_precision=True, assume_centered=False, support_fraction=None, contamination=0.1,
                 random_state=None, numeric_mode=None, device=None):
        super().__init__(store_precision=store_precision, assume_centered=assume_centered,
                         support_fraction=support_fraction, random_state=random_state, numeric_mode=numeric_mode, device=device)
        self.contamination = contamination

    def fit(self, X, y=None):
        """Fit the robust model and set ``offset_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        return _MCD_CALL(self, "fit", (X,), _MCD_CONTEXT)

    def score_samples(self, X):
        """Return the negated squared Mahalanobis distance of each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples,), float64
        """
        return _MCD_CALL(self, "score_samples", (X,), _MCD_CONTEXT)

    def decision_function(self, X):
        """Return ``score_samples(X) - offset_``; negative means outlier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples,), float64
        """
        return _MCD_CALL(self, "decision_function", (X,), _MCD_CONTEXT)

    def predict(self, X):
        """Label each sample 1 (inlier) or -1 (outlier).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples,), int32
        """
        return _MCD_CALL(self, "predict", (X,), _MCD_CONTEXT)

    def fit_predict(self, X, y=None):
        """Fit the model, then return ``predict(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples,), int32
        """
        return _MCD_CALL(self, "fit_predict", (X,), _MCD_CONTEXT)

    # Lane cpu4-python: the x_metrics device program (`accuracy_fraction`:
    # exact match counts, the weight total its PairSum, the ratio binary64
    # on the device; the host column runs the same units) replaces the host
    # loop `x_decomp_accuracy`.
    def score(self, X, y, sample_weight=None):
        """Return the accuracy of ``predict(X)`` against labels y.

        As scikit-learn's ``EllipticEnvelope.score``: the (weighted) fraction
        of exact label matches.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
            True labels (1 inlier, -1 outlier).
        sample_weight : array-like of shape (n_samples,) or None, default None

        Returns
        -------
        float

        Raises
        ------
        ValueError
            If y or sample_weight has a different length than X.
        ZeroDivisionError
            If the weights sum to zero.
        """
        return _MCD_CALL(self, "elliptic_score", (X, y, sample_weight), _MCD_CONTEXT)


from ._native_decomp_kit_bridge import connect_public as _connect_decomp_kit  # noqa: E402
# The native MinCovDet owner (bindings/mcd_native_door.mojo): MinCovDet, EllipticEnvelope.
_MCD_CALL, _MCD_CONTEXT = _connect_decomp_kit("mcd_native_call", elliptic_envelope_class=EllipticEnvelope)
# glue: these classes' `device=` door (`_decomp_common._DEVICE_DOORS`), once at import
_DEVICE_DOORS["mcd"] = (_MCD_CALL, _MCD_CONTEXT)
