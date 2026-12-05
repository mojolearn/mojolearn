# SPDX-License-Identifier: Apache-2.0
"""CPU inference and fit for saved IsolationForest models: the isolation
forest's host class (moved whole from `_classical_host.py` by lane
host-glue-split-1, 2026-11-28; the shared base is `_host_common.py`). It binds
the iforest host binding, which carries the isolation forest entries (the svm
host binding did until lane binding-split-1, 2026-11-28). The random
forest, extra-trees and gradient-boosting twins are `_forest_host.py` and
`_gbdt_host.py`. This module holds no arithmetic.
"""
from . import _host_common as _c
from ._host_common import (
    _CLASSICAL, _NATIVE_HOST_FITS, _NATIVE_HOST_INITIALIZERS, _native_classical, _native_host_fit_method,
    _native_host_inference_method, _native_host_initializer,
)
from ._native_host_archive_predict import X as _X, call as _call
from ._iforest_impl import IsolationForest, _IFOREST_FORMAT, _IFOREST_FORMAT_FOREST

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn_iforest": "_mojolearn_iforest_host",
}
_c.register_basenames(_HOST_BASENAMES)


class HostIsolationForest(_c._NativeArchiveLoad, _c._HostBound, IsolationForest):
    """Score samples with a saved isolation forest on the CPU."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_x",)
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (18, 0)
    _mojolearn_member_host = True

    def model_sha256(self):
        """Hash the stored training rows without model options or archive metadata.

        Arrays contribute physical storage bytes; NumPy arrays contribute
        logical C-order bytes.

        Returns
        -------
        str
            The 64-character hexadecimal SHA-256 digest.

        Examples
        --------
        >>> digest = model.model_sha256()
        """
        return _native_classical(self, "host_density_hash", ("iforest",), _CLASSICAL)

    @_native_host_initializer
    def __init__(self, *, n_estimators=100, max_samples="auto", max_depth=None, max_features=1.0,
                 bootstrap=False, contamination="auto", random_state=None, warm_start=False,
                 n_jobs=None, verbose=False, output_type=None, numeric_mode=None):
        """Create a CPU isolation forest with the supplied options.

        Parameters
        ----------
        n_estimators : int, default=100
            Number of isolation trees.
        max_samples : int, float or str, default="auto"
            Training sample count or fraction per tree.
        max_depth : int or None, default=None
            Maximum tree depth.
        max_features : int or float, default=1.0
            Feature count or fraction per tree.
        bootstrap : bool, default=False
            Whether trees sample rows with replacement.
        contamination : float or str, default="auto"
            Expected outlier fraction or automatic threshold selection.
        random_state : int or None, default=None
            Random seed.
        warm_start : bool, default=False
            Whether subsequent training extends an existing forest.
        n_jobs : int or None, default=None
            Worker count option.
        verbose : bool, default=False
            Verbosity option.
        output_type : str or None, default=None
            Preferred output container.
        numeric_mode : str or None, default=None
            Numeric mode recorded with the estimator.

        Returns
        -------
        HostIsolationForest
            The estimator, ready to receive saved state.

        Examples
        --------
        >>> model = HostIsolationForest(n_estimators=20)
        """
        return _native_classical(self, "host_density_initialize", ("iforest", n_estimators, max_samples, max_depth,
                                  max_features, bootstrap, contamination, random_state, warm_start,
                                  n_jobs, verbose, output_type, numeric_mode), _CLASSICAL)

    @_native_host_fit_method
    def fit(self, X, y=None):
        """Fit a seeded isolation forest to finite dense training samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Dense training samples, converted to float32 when necessary.
        y : array-like, default=None
            Optional target validated for compatibility and otherwise ignored.

        Returns
        -------
        self
            The fitted isolation forest with its learned anomaly threshold.

        Examples
        --------
        >>> model = model.fit(X)
        """
        return _native_classical(self, "host_iforest_fit", (X, y), _CLASSICAL)

    def fit_predict(self, X, y=None):
        """Fit on `X` and return `predict(X)`, both on the CPU.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Dense training samples.
        y : array-like, default=None
            Ignored.

        Returns
        -------
        array-like of shape (n_samples,)
            -1 for an anomaly, 1 for an inlier.

        Examples
        --------
        >>> labels = model.fit_predict(X)
        """
        return self.fit(X, y=y).predict(X)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _c._register_host_inference_class(cls)

    def save(self, path):
        """Write the fitted model and its options to a deterministic NPZ archive.

        Parameters
        ----------
        path : str, path-like or binary file
            Destination for the fitted training rows and model metadata.

        Returns
        -------
        path
            The supplied destination, ready for ``host_model`` or ``load``.

        Examples
        --------
        >>> model.save("model.npz")
        """
        return _native_classical(self, "host_density_save", ("iforest", path), _CLASSICAL)

    @_native_host_inference_method
    def score_samples(self, X):
        """Return anomaly scores, with lower scores indicating more anomalous samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Dense query samples with the fitted feature count.

        Returns
        -------
        array-like of shape (n_samples,)
            Float64 scores, one per input row.

        Examples
        --------
        >>> scores = model.score_samples(X)
        """
        return _native_classical(self, "host_infer_score_samples", (X,), _CLASSICAL)

    @_native_host_inference_method
    def decision_function(self, X):
        """Return scores relative to the fitted anomaly threshold.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Dense query samples with the fitted feature count.

        Returns
        -------
        array-like of shape (n_samples,)
            Float64 decisions; negative values indicate anomalies.

        Examples
        --------
        >>> decisions = model.decision_function(X)
        """
        return _native_classical(self, "host_infer_decision_function", (X,), _CLASSICAL)

    @_native_host_inference_method
    def predict(self, X):
        """Label each sample as an anomaly or inlier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Dense query samples with the fitted feature count.

        Returns
        -------
        array-like of shape (n_samples,)
            Int32 labels: -1 for anomalies and 1 for inliers.

        Examples
        --------
        >>> labels = model.predict(X)
        """
        return _native_classical(self, "host_infer_predict", (X,), _CLASSICAL)


_c.publish(HostIsolationForest=HostIsolationForest)
_c.register_formats({
    _IFOREST_FORMAT: {"IsolationForest": HostIsolationForest},
    # lane fix-iforest-save-device-forest: the saved forest (no training rows)
    _IFOREST_FORMAT_FOREST: {"IsolationForest": HostIsolationForest},
})

# Import-time connection of this family's complete explicit CPU prediction owner.
_c.host_entries("_mojolearn_iforest_host", ("iforest_resident_release",))  # glue: fixed CPU prediction ABI
# CPU training is public. Replace only this complete native fit after
# mixin class setup; inherited/overridden operations keep their guards.
HostIsolationForest.fit = _NATIVE_HOST_FITS["HostIsolationForest.fit"]
HostIsolationForest.__init__ = _NATIVE_HOST_INITIALIZERS["HostIsolationForest.__init__"]
_c.register_inference({HostIsolationForest: "iforest"}, (HostIsolationForest,))

# Complete fixed recipe, after the class descriptor above has finished setup.
_c.register_predictions(
    {"HostIsolationForest": HostIsolationForest},
    {"HostIsolationForest": (_call(_native_classical, "archive_infer_predict", _CLASSICAL, _X), None)})
