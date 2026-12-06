# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PLSRegression, PLSCanonical, CCA and the import-time connection of their native owner
(bindings/pls_native_door.mojo), with the metrics door their `score` runs through.

Moved whole out of `_expansion_decomp.py` (lane py-algo-b3, 2026-11-28); `_expansion_decomp`,
`mojolearn.cross_decomposition` and `mojolearn.<name>` still name these classes.
"""
from . import _native_family_bridge
from ._decomp_common import _Base
from ._feature_names import names_rule, PREFIXED

__all__ = ["PLSRegression", "PLSCanonical", "CCA"]


class _PLS(_Base):
    """sklearn `cross_decomposition/_pls.py::_PLS` (NIPALS): `fit`,
    `_get_first_singular_vectors_power_method`, `_center_scale_xy`,
    `_get_first_singular_vectors_svd` (PLSCanonical algorithm='svd'),
    `_svd_flip_1d`, `transform`, `inverse_transform`, `predict`."""
    # The native PLS envelope preserves _mode/_sk_validate lifecycle and
    # public result handling; no Python decorators surround these operations.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "regressor"
    _sklearn_target_tags = {"multi_output": True}
    _parameters = ("n_components", "scale", "max_iter", "tol", "copy", "numeric_mode", "device")
    _deflation = "regression"
    _pmode = "A"
    # Takes `device=`: the x_decomp entries of every operation and the metrics
    # module of `score` are the estimator's (bindings/pls_native_door.mojo).
    # The value is checked in compiled code by the declared constructor and
    # the declared `set_params`; no public call reads it.
    _mojolearn_device = True

    # fit, fit_transform, transform, inverse_transform and predict are one
    # call each into the native PLS owner (bindings/pls_native_door.mojo), which
    # reads `_deflation` / `_pmode` from the class.
    def __init__(self, n_components=2, *, scale=True, max_iter=500, tol=1e-06, copy=True, numeric_mode=None,
                 device=None):
        self.n_components, self.scale, self.max_iter, self.tol, self.copy = n_components, scale, max_iter, tol, copy
        self.numeric_mode = numeric_mode
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the
            compiled binary the estimator uses.
        """
        return _PLS_CALL(self, "vendor_used", (), _PLS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _PLS_CALL(self, "numeric_mode_used", (), _PLS_CONTEXT)

    def __sklearn_tags__(self):
        # scikit-learn's _PLS tags: a projection model, not scored as a
        # regressor by its estimator checks (poor_score)
        tags = super().__sklearn_tags__()
        tags.regressor_tags.poor_score = True
        return tags

    def fit(self, X, Y):
        """Fit the model to X and Y.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        Y : array-like of shape (n_samples,) or (n_samples, n_targets)

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If Y is missing or ``n_components`` is out of range.
        """
        return _PLS_CALL(self, "fit", (X, Y, None), _PLS_CONTEXT)

    #: Output names `<class name lowercased><i>`, scikit-learn's (bindings/feature_names_pack.mojo); with it
    #: PLSRegression, PLSCanonical and CCA have `set_output` (a table for the X scores; the Y scores of a
    #: transform given Y stay an array, as scikit-learn wraps only the first item).
    get_feature_names_out = names_rule(PREFIXED, "x_rotations_", 1)

    def transform(self, X, y=None, Y=None, copy=True):
        """Project X (and optionally Y) onto the fitted rotations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y, Y : array-like of shape (n_samples, n_targets), optional
            Targets to project as well (either name).
        copy : bool, default True
            Accepted for scikit-learn compatibility; inputs are never modified.

        Returns
        -------
        x_scores : ndarray of shape (n_samples, n_components), float32
        y_scores : ndarray of shape (n_samples, n_components), float32
            Returned only when Y is given.
        """
        return _PLS_CALL(self, "transform", (X, y, Y), _PLS_CONTEXT)

    def inverse_transform(self, X, y=None, Y=None):
        """Map scores back to the original X (and optionally Y) space.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)
            X scores.
        y, Y : array-like of shape (n_samples, n_components), optional
            Y scores (either name).

        Returns
        -------
        X_reconstructed : ndarray of shape (n_samples, n_features), float32
        Y_reconstructed : ndarray of shape (n_samples, n_targets), float32
            Returned only when Y scores are given.
        """
        return _PLS_CALL(self, "inverse_transform", (X, y, Y), _PLS_CONTEXT)

    def predict(self, X, copy=True):
        """Predict targets for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        copy : bool, default True
            Accepted for scikit-learn compatibility; X is never modified.

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, n_targets), float32
            One-dimensional when the model was fitted with a 1-D Y.
        """
        return _PLS_CALL(self, "predict", (X,), _PLS_CONTEXT)

    def fit_transform(self, X, y=None):
        """Fit the model, then return ``transform(X, y)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,) or (n_samples, n_targets)

        Returns
        -------
        x_scores, y_scores : ndarray of shape (n_samples, n_components), float32
        """
        return _PLS_CALL(self, "fit_transform", (X, y, None), _PLS_CONTEXT)

    def score(self, X, y, sample_weight=None):
        """Coefficient of determination R^2 of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True targets.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            R^2, averaged uniformly over outputs; 1.0 is a perfect fit.
        """
        return _PLS_CALL(self, "score",
                         (X, y, sample_weight), _PLS_CONTEXT)


# NIPALS, mode A, regression deflation.
class PLSRegression(_PLS):
    """Partial least squares regression.

    Follows scikit-learn's ``PLSRegression`` (NIPALS algorithm). If Y's
    residual becomes constant before ``n_components`` are found, a warning
    is issued and fewer components are kept.

    Parameters
    ----------
    n_components : int, default 2
        Number of components to keep, between 1 and ``n_features``.
    scale : bool, default True
        Scale X and Y to unit variance.
    max_iter : int, default 500
        Maximum NIPALS iterations per component.
    tol : float, default 1e-06
        NIPALS convergence tolerance.
    copy : bool, default True
        Accepted for scikit-learn compatibility; inputs are never modified.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the model is fitted and predicts. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a
        GPU installation. Other values raise `ValueError`.

    Attributes
    ----------
    x_weights_, y_weights_ : ndarray of shape (n_features, n_components), (n_targets, n_components)
    x_loadings_, y_loadings_ : ndarray of shape (n_features, n_components), (n_targets, n_components)
    x_rotations_, y_rotations_ : ndarray of shape (n_features, n_components), (n_targets, n_components)
    coef_ : ndarray of shape (n_targets, n_features)
    intercept_ : ndarray of shape (n_targets,)
    n_iter_ : list of int
        NIPALS iterations for each component.
    n_features_in_ : int
    x_scores_, y_scores_ : ndarray of shape (n_samples, n_components)
        Scores of the training data.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ rng.random(8, dtype=np.float32)
    >>> pred = mojolearn.PLSRegression(n_components=2).fit(X, y).predict(X)
    """
    _deflation, _pmode = "regression", "A"
    # The member ABI (core/member_abi.mojo): family 22 (Pls), kind 0.
    _mojolearn_member = (22, 0)

    def fit(self, X, y=None, Y=None):
        """Fit the model to X and the targets (``y`` or ``Y``).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y, Y : array-like of shape (n_samples,) or (n_samples, n_targets)
            Targets (either name).

        Returns
        -------
        self
        """
        return _PLS_CALL(self, "fit", (X, y, Y), _PLS_CONTEXT)


# Mode A, canonical deflation.
class PLSCanonical(_PLS):
    """Partial least squares in canonical form.

    Follows scikit-learn's ``PLSCanonical``: finds paired directions in X
    and Y with maximal covariance, deflating both blocks symmetrically.

    Parameters
    ----------
    n_components : int, default 2
        Number of components to keep, between 1 and
        ``min(n_samples, n_features, n_targets)``.
    scale : bool, default True
        Scale X and Y to unit variance.
    algorithm : {"nipals", "svd"}, default "nipals"
        How the first singular vectors of each step are found. Any other
        value raises ValueError at construction.
    max_iter : int, default 500
        Maximum NIPALS iterations per component.
    tol : float, default 1e-06
        NIPALS convergence tolerance.
    copy : bool, default True
        Accepted for scikit-learn compatibility; inputs are never modified.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the model is fitted and predicts. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a
        GPU installation. Other values raise `ValueError`.

    Attributes
    ----------
    x_weights_, y_weights_ : ndarray of shape (n_features, n_components), (n_targets, n_components)
    x_loadings_, y_loadings_ : ndarray of shape (n_features, n_components), (n_targets, n_components)
    x_rotations_, y_rotations_ : ndarray of shape (n_features, n_components), (n_targets, n_components)
    coef_ : ndarray of shape (n_targets, n_features)
    intercept_ : ndarray of shape (n_targets,)
    n_iter_ : list of int
        NIPALS iterations for each component.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.random((1000, 8), dtype=np.float32), rng.random((1000, 3), dtype=np.float32)
    >>> xs, ys = mojolearn.PLSCanonical(n_components=2).fit(X, Y).transform(X, Y)
    """
    _deflation, _pmode = "canonical", "A"
    # The member ABI (core/member_abi.mojo): family 22 (Pls), kind 1.
    _mojolearn_member = (22, 1)
    _parameters = ("n_components", "scale", "algorithm", "max_iter", "tol", "copy", "numeric_mode", "device")

    def __init__(self, n_components=2, *, scale=True, algorithm="nipals", max_iter=500, tol=1e-06, copy=True,
                 numeric_mode=None, device=None):
        self.algorithm = algorithm
        super().__init__(n_components, scale=scale, max_iter=max_iter, tol=tol, copy=copy, numeric_mode=numeric_mode,
                         device=device)


# NIPALS, mode B (the pseudo-inverses of X and Y), canonical deflation.
class CCA(_PLS):
    """Canonical correlation analysis.

    Follows scikit-learn's ``CCA`` (NIPALS algorithm): finds paired
    directions in X and Y with maximal correlation.

    Parameters
    ----------
    n_components : int, default 2
        Number of components to keep, between 1 and
        ``min(n_samples, n_features, n_targets)``.
    scale : bool, default True
        Scale X and Y to unit variance.
    max_iter : int, default 500
        Maximum NIPALS iterations per component.
    tol : float, default 1e-06
        NIPALS convergence tolerance.
    copy : bool, default True
        Accepted for scikit-learn compatibility; inputs are never modified.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the model is fitted and predicts. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a
        GPU installation. Other values raise `ValueError`.

    Attributes
    ----------
    x_weights_, y_weights_ : ndarray of shape (n_features, n_components), (n_targets, n_components)
    x_loadings_, y_loadings_ : ndarray of shape (n_features, n_components), (n_targets, n_components)
    x_rotations_, y_rotations_ : ndarray of shape (n_features, n_components), (n_targets, n_components)
    coef_ : ndarray of shape (n_targets, n_features)
    intercept_ : ndarray of shape (n_targets,)
    n_iter_ : list of int
        NIPALS iterations for each component.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.random((1000, 8), dtype=np.float32), rng.random((1000, 3), dtype=np.float32)
    >>> xs, ys = mojolearn.CCA(n_components=2).fit(X, Y).transform(X, Y)
    """
    _deflation, _pmode = "canonical", "B"
    # The member ABI (core/member_abi.mojo): family 22 (Pls), kind 2.
    _mojolearn_member = (22, 2)



from ._native_decomp_kit_bridge import connect_public as _connect_decomp_kit  # noqa: E402
# The native PLS owner (bindings/pls_native_door.mojo): PLSRegression, PLSCanonical, CCA.
# `score` runs R^2 on the score binding (`_mojolearn_score`, bindings/pls_native_door.mojo `mcls_score_r2`)
# inside the same call; the native PLS owner selects and checks the binding after entering compiled code.
# (lane untangle-bridges-2, 2026-12-02: it connected `_metrics_impl` and the whole metrics binding here.)
_native_family_bridge.connect_bindings("_mojolearn_score")
_PLS_CALL, _PLS_CONTEXT = _connect_decomp_kit("pls_native_call", pls_regression_class=PLSRegression,
                                              pls_canonical_class=PLSCanonical, pls_cca_class=CCA)
# The score binding's route (bindings/estimator_binding_pyapi_door.mojo `estimator_binding_routed`) reads the
# import-time connection tables `connect_bindings` wrote into the shared context; the kit context is its own
# `_state_context()`, so they are named here, the same dict objects (lane verify-fix, 2026-12-04: every PLS score
# refused with "ValueError: 'family_binding_connections'" since untangle-bridges-2; lane x-decomp-pls).
# A 2-D target's R^2 (or any non-default option) runs the x_metrics program, which reads the metrics tables
# (`family_metrics_prog_context`, `family_metrics_undefined`) from this context too: `_metrics_common` writes them
# into the shared context at its import (the estimator hub imports it for every estimator anyway, so this adds no
# module load), and they are named here with the connection tables (lane TFIX2-NEIGH, 2026-12-05: every 2-D PLS
# score refused with "ValueError: 'family_metrics_prog_context'" since untangle-bridges-2, 1dd0222eee, moved the
# score off the metrics owner's own context).
from . import _metrics_common  # noqa: E402,F401 - its import writes the metrics tables into the shared context
_PLS_SHARED = _native_family_bridge.shared_context()
for _pls_key in ("family_binding_connections", "family_binding_offerings", "family_binding_readers",  # glue: import
                 "family_binding_connections_cpu", "family_mode_set_type", "family_mode_set_fields",
                 "family_metrics_prog_context", "family_metrics_undefined"):
    if _pls_key in _PLS_SHARED:
        _PLS_CONTEXT[_pls_key] = _PLS_SHARED[_pls_key]
del _PLS_SHARED, _pls_key
