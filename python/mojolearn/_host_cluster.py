# SPDX-License-Identifier: Apache-2.0
"""CPU inference for saved KernelDensity, DBSCAN, AgglomerativeClustering,
KMeans, GaussianMixture, HDBSCAN and SpectralClustering models: the clustering
and density family's host classes (moved whole from `_classical_host.py` by
lane host-glue-split-1, 2026-11-28; the shared base is `_host_common.py`).

KernelDensity, DBSCAN and AgglomerativeClustering bind the density host
binding (the estimators host binding's entries until lane binding-split-2,
2026-11-28), KMeans the core host binding, GaussianMixture and HDBSCAN their
inference-only bindings (the binding a wheel ships, never the reference one,
so a GPU box checks the binary a CPU-only install runs) and
SpectralClustering the spectral host binding (the metrics host binding's
entry until lane binding-split-3, 2026-11-28). This module holds no arithmetic.
"""
from . import _host_common as _c
from . import _hierarchy_impl, _spectral_impl, density, mixture
from ._host_common import (
    _CLASSICAL, _NATIVE_HOST_FITS, _NATIVE_HOST_INITIALIZERS, _native_classical, _native_host_fit_method,
    _native_host_inference_method, _native_host_initializer,
)
from ._native_host_archive_predict import X as _X, call as _call, constant as _constant
from ._hierarchy_impl import AgglomerativeClustering, _AGGLOMERATIVE_FORMAT, _ALL_METRICS
from ._spectral_impl import SpectralClustering, _CLUSTER_AFFINITIES, _SPECTRAL_FORMAT
from .cluster import KMeans, _INIT_NAMES, _KMEANS_FORMAT, _METRIC_NAMES
from .density import DBSCAN, KernelDensity, _DBSCAN_FORMAT, _KDE_FORMAT, _METRICS
from .hdbscan import HDBSCAN, _HDBSCAN_FORMAT
from .mixture import GaussianMixture, _GMM_FORMAT

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn_density": "_mojolearn_density_host",
    "_mojolearn": "_mojolearn_core_host",
    # The inference-only binding a wheel ships, never the reference one, so
    # a GPU box checks the binary a CPU-only install runs.
    "_mojolearn_mixture": "_mojolearn_mixture_infer_host",
    "_mojolearn_hdbscan": "_mojolearn_hdbscan_infer_host",
    "_mojolearn_spectral": "_mojolearn_spectral_host",
}
_c.register_basenames(_HOST_BASENAMES)


class HostKernelDensity(_c._NativeArchiveLoad, _c._HostBound, KernelDensity):
    """Evaluate a saved kernel density model on the CPU."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_x", "_w")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (27, 0)
    _mojolearn_member_host = True

    def model_sha256(self):
        """Hash the stored training rows and optional weights in field-name order.

        Arrays contribute physical storage bytes; NumPy arrays contribute
        logical C-order bytes. Model options are not included.

        Returns
        -------
        str
            The 64-character hexadecimal SHA-256 digest.

        Examples
        --------
        >>> digest = model.model_sha256()
        """
        return _native_classical(self, "host_density_hash", ("kde",), _CLASSICAL)

    @_native_host_initializer
    def __init__(self, *, bandwidth=1.0, algorithm="auto", kernel="gaussian", metric="euclidean",
                 atol=0, rtol=0, breadth_first=True, leaf_size=40, metric_params=None, numeric_mode=None):
        """Create a CPU kernel density estimator with the supplied options.

        Parameters
        ----------
        bandwidth : float, default=1.0
            Kernel bandwidth.
        algorithm : str, default="auto"
            Density evaluation algorithm.
        kernel : str, default="gaussian"
            Density kernel.
        metric : str, default="euclidean"
            Distance metric.
        atol, rtol : float, default=0
            Absolute and relative approximation tolerances.
        breadth_first : bool, default=True
            Tree traversal option.
        leaf_size : int, default=40
            Tree leaf size option.
        metric_params : dict or None, default=None
            Additional distance metric options.
        numeric_mode : str or None, default=None
            Numeric mode recorded with the estimator.

        Returns
        -------
        HostKernelDensity
            The estimator, ready to receive training rows or saved state.

        Examples
        --------
        >>> model = HostKernelDensity(bandwidth=0.5)
        """
        return _native_classical(self, "host_density_initialize", ("kde", bandwidth, kernel, metric, algorithm,
                                  atol, rtol, breadth_first, leaf_size, metric_params, numeric_mode), _CLASSICAL)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _c._register_host_inference_class(cls)

    @_native_host_fit_method
    def fit(self, X, y=None, sample_weight=None):
        """Store finite training rows and optional nonnegative weights on the CPU.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_samples, n_features)
            Training rows, converted to float32 when necessary.
        y : array-like, default=None
            Optional target validated for compatibility and otherwise ignored.
        sample_weight : scalar or array-like of shape (n_samples,), default=None
            Finite nonnegative row weights containing at least one positive value.

        Returns
        -------
        self
            The fitted density estimator.

        Examples
        --------
        >>> model = model.fit(X, sample_weight=weights)
        """
        return _native_classical(self, "host_kde_fit", (X, y, sample_weight), _CLASSICAL)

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
        return _native_classical(self, "host_density_save", ("kde", path), _CLASSICAL)

    @_native_host_inference_method
    def score_samples(self, X):
        """Return the log density at each query sample.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_queries, n_features)
            Query samples with the fitted feature count.

        Returns
        -------
        array-like of float32
            One log density per query; compact-kernel misses return -3.4028235e38.

        Examples
        --------
        >>> densities = model.score_samples(X)
        """
        return _native_classical(self, "host_infer_score_samples", (X,), _CLASSICAL)

    @_native_host_inference_method
    def score(self, X, y=None):
        """Return the total log density using the fixed native summation order.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_queries, n_features)
            Query samples with the fitted feature count.
        y : ignored
            Accepted for compatibility with estimator scoring interfaces.

        Returns
        -------
        float
            Total log density of the queries.

        Examples
        --------
        >>> total_log_density = model.score(X)
        """
        return _native_classical(self, "host_infer_score", (X, y), _CLASSICAL)


class HostDBSCAN(_c._NativeArchiveLoad, _c._HostBound, DBSCAN):
    """`DBSCAN.predict` from a saved `prediction_data=True` model through
    `_mojolearn_density_host.labeled_reference_predict`
    (lane/inference-transductive-predict, 2026-09-15, DEVIATION 2740)."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("components_", "core_sample_indices_", "_core_labels")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (27, 1)
    _mojolearn_member_host = True


class HostAgglomerativeClustering(_c._NativeArchiveLoad, _c._HostBound, AgglomerativeClustering):
    """`AgglomerativeClustering.predict` from a saved model through the
    estimators host binding; the fit's solver family does not ship."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_fit_X", "labels_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (29, 0)
    _mojolearn_member_host = True


class HostKMeans(_c._NativeArchiveLoad, _c._HostBound, KMeans):
    """`KMeans.predict` and `KMeans.transform` from a saved model through
    `_mojolearn_core_host`'s `kmeans_predict` and `kmeans_transform`
    (lane/kmeans-save, 2026-09-16). The arithmetic is
    `cluster/host/kmeans_oracle.mojo`, the fit's own final assignment, so a
    model fitted on a GPU labels a row on a CPU with the GPU's bits. The
    cosine metric is refused by name inside `host_validate_params`, as it is
    at fit, so the refusal is the same one on both sides.

    `labels_` is in the file and in the hash: it is the fit's assignment of
    the training rows, and it is what a caller checks `predict` against.
    """
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("cluster_centers_", "labels_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (24, 0)
    _mojolearn_member_host = True


    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _c._register_host_inference_class(cls)


    @_native_host_inference_method
    def predict(self, X):
        """Return the nearest fitted center index for each input row."""
        return _native_classical(self, "host_infer_predict", (X,), _CLASSICAL)

    @_native_host_inference_method
    def transform(self, X):
        """Return distances from each input row to the fitted centers."""
        return _native_classical(self, "host_infer_transform", (X,), _CLASSICAL)


class HostGaussianMixture(_c._NativeArchiveLoad, _c._HostBound, GaussianMixture):
    """score_samples, predict_proba, predict, score, bic and aic of a saved
    GaussianMixture through the inference-only mixture binding."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("weights_", "means_", "covariances_", "precisions_cholesky_", "log_det_chol_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (26, 0)
    _mojolearn_member_host = True


class HostHDBSCAN(_c._NativeArchiveLoad, _c._HostBound, HDBSCAN):
    """A saved HDBSCAN that `mojolearn.hdbscan.approximate_predict` accepts,
    predicting through the inference-only hdbscan binding."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_raw_data", "core_distances_", "labels_")


class HostSpectralClustering(_c._NativeArchiveLoad, _c._HostBound, SpectralClustering):
    """`SpectralClustering.predict` from a saved `prediction_data=True`
    model through `_mojolearn_spectral_host.spectral_predict`, which runs no
    fit (lane/spectral-predict, 2026-09-15, DEVIATION 2860)."""
    __module__ = _c._FACADE
    _BINDING = "_mojolearn_spectral"
    _HOST_ARRAYS = ("_pd_eigenvalues", "_pd_eigenvectors", "_pd_diag", "_pd_centroids", "_fit_X", "labels_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (30, 0)
    _mojolearn_member_host = True


_c.publish(HostKernelDensity=HostKernelDensity, HostDBSCAN=HostDBSCAN,
           HostAgglomerativeClustering=HostAgglomerativeClustering, HostKMeans=HostKMeans,
           HostGaussianMixture=HostGaussianMixture, HostHDBSCAN=HostHDBSCAN,
           HostSpectralClustering=HostSpectralClustering)

# This family's fixed archive metadata (the compiled owner's saved-option
# admission of its formats), then its saved formats.
_c.publish_archive(host_archive_kmeans_metrics=dict(_METRIC_NAMES),
                   host_archive_kmeans_starts=dict(_INIT_NAMES),
                   host_archive_dbscan_metrics=tuple(_METRICS),
                   host_archive_spectral_affinities=tuple(_CLUSTER_AFFINITIES),
                   host_archive_agglo_metrics=tuple(_ALL_METRICS))
_c.register_formats({
    _SPECTRAL_FORMAT: {"SpectralClustering": HostSpectralClustering},
    _KDE_FORMAT: {"KernelDensity": HostKernelDensity},
    _GMM_FORMAT: {"GaussianMixture": HostGaussianMixture},
    _HDBSCAN_FORMAT: {"HDBSCAN": HostHDBSCAN},
    _DBSCAN_FORMAT: {"DBSCAN": HostDBSCAN},
    _AGGLOMERATIVE_FORMAT: {"AgglomerativeClustering": HostAgglomerativeClustering},
    # lane/kmeans-save (2026-09-16): a saved k-means model, every metric and
    # every start in ONE format, predicted on the core host binding.
    _KMEANS_FORMAT: {"KMeans": HostKMeans},
})

# Import-time connection of this family's complete explicit CPU prediction owners.
# lane binding-split-2: this family's binary only. `py2mojo_rows` and `py2mojo_linear_flags` (the
# estimators host's) are recorded by `_host_linear`; no compiled owner reads them from this table.
_c.host_entries("_mojolearn_density_host", ("kde_score_samples",))  # glue: fixed CPU prediction ABI
_c.host_entries("_mojolearn_core_host", ("kmeans_predict", "kmeans_transform"))  # glue: fixed CPU prediction ABI
# CPU training is public. Replace only this complete native fit after
# mixin class setup; inherited/overridden operations keep their guards.
HostKernelDensity.fit = _NATIVE_HOST_FITS["HostKernelDensity.fit"]
HostKernelDensity.__init__ = _NATIVE_HOST_INITIALIZERS["HostKernelDensity.__init__"]
_c.register_inference({HostKMeans: "kmeans", HostKernelDensity: "kde"}, (HostKMeans, HostKernelDensity))

# Complete fixed recipes are connected only after every host owner and class
# descriptor above has finished setup. Public prediction performs no imports.
_mixture_host = _c.load_binding(_HOST_BASENAMES[HostGaussianMixture._BINDING])
_estimators_host = _c.load_binding(_HOST_BASENAMES["_mojolearn_density"])  # lane binding-split-2: the density host
_spectral_host = _c.load_binding(_HOST_BASENAMES[HostSpectralClustering._BINDING])
_c.register_predictions(
    {"HostKernelDensity": HostKernelDensity, "HostDBSCAN": HostDBSCAN,
     "HostAgglomerativeClustering": HostAgglomerativeClustering, "HostKMeans": HostKMeans,
     "HostGaussianMixture": HostGaussianMixture, "HostHDBSCAN": HostHDBSCAN,
     "HostSpectralClustering": HostSpectralClustering},
    {"HostKernelDensity": (None, None),
     "HostHDBSCAN": (None, None),
     "HostKMeans": (_call(_native_classical, "archive_infer_predict", _CLASSICAL, _X), None),
     "HostGaussianMixture": (
         _call(mixture._NATIVE, "family_mix_gmm_predict", mixture._NATIVE_CONTEXT, _constant(_mixture_host), _X),
         _call(mixture._NATIVE, "family_mix_gmm_predict_proba", mixture._NATIVE_CONTEXT, _constant(_mixture_host), _X)),
     # the three saved clustering prediction recipes
     "HostDBSCAN": (_call(density._NATIVE, "family_cfb_dbscan_predict", density._NATIVE_CONTEXT,
                          _constant(_estimators_host), _X), None),
     "HostAgglomerativeClustering": (_call(_hierarchy_impl._NATIVE, "family_cfb_agglo_predict",
                                           _hierarchy_impl._NATIVE_CONTEXT, _constant(_estimators_host), _X), None),
     "HostSpectralClustering": (_call(_spectral_impl._NATIVE, "family_cfb_sc_predict",
                                      _spectral_impl._NATIVE_CONTEXT, _constant(_spectral_host), _X), None)},
    (_mixture_host, _estimators_host, _spectral_host))

# glue: inherited clustering methods use native public lifecycle owners.
# Bind their saved Host classes to these exact CPU modules, independently
# of the installation's selected GPU mode. Runtime never calls _HostBound._bind.
from ._native_host_archive_predict import connect_host_routes as _connect_host_routes  # noqa: E402
_connect_host_routes(_CLASSICAL, (  # glue: three fixed CPU owner connections at import
    (HostDBSCAN, "_mojolearn_density", _estimators_host, "density_numeric_mode"),
    (HostAgglomerativeClustering, "_mojolearn_density", _estimators_host, "density_numeric_mode"),
    (HostSpectralClustering, "_mojolearn_spectral", _spectral_host, "spectral_numeric_mode")))
del _mixture_host, _estimators_host, _spectral_host, _connect_host_routes
