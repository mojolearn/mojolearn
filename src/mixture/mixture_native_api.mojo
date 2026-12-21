# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed transport for the default GaussianMixture entries (`gmm_fit`,
`gmm_fit_predict`, `gmm_score_samples`, `gmm_predict_proba`, `gmm_predict`,
`gmm_score_bic_aic`) of `_mojolearn_mixture` and `_mojolearn_mixture_host`.

The mixture door (bindings/mixture_public_native_pack.mojo) used to build two Python
lists per call (addresses, params), call the binding's Python entry and let
it unpack every word with `Int(py=)` / `Float64(py=)`. This descriptor
carries the same words as plain integers and floats; the two names
(`covariance_type`, `init_params`) cross as NUL-terminated UTF-8 addresses
and are decoded by the same `*_from_name` functions, so every by-name
refusal is unchanged. Same bodies, same words: the bits do not move."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed

comptime MIXTURE_NATIVE_ABI = "mojolearn.mixture.native.v1"
comptime MIXTURE_NATIVE_COUNT = 10
comptime MIXTURE_NATIVE_MODE = 0
comptime MIXTURE_NATIVE_CAPABILITIES = 1
comptime MIXTURE_NATIVE_FIT = 2
comptime MIXTURE_NATIVE_SCORE_SAMPLES = 3
comptime MIXTURE_NATIVE_PREDICT_PROBA = 4
comptime MIXTURE_NATIVE_PREDICT = 5
comptime MIXTURE_NATIVE_SCORE_BIC_AIC = 6
# THE RESIDENT FORMS (lane vdf-scope-cluster2b, 2026-11-24; GPU image only, capability
# MIXTURE_CAP_DEV_STORE): the fit's words with `source` the id of a slot of the
# image's resident store (mixture/mixture_store.mojo) instead of a host address;
# the scoring words likewise, plus p[5] the scoring operation
# (MIXTURE_NATIVE_SCORE_SAMPLES .. MIXTURE_NATIVE_SCORE_BIC_AIC). Same bodies on
# the device X, so the same bits as the host-address forms.
comptime MIXTURE_NATIVE_FIT_STORE = 7
comptime MIXTURE_NATIVE_SCORE_STORE = 8
# GaussianMixture.sample (lane typed-core-L4 wave 5b; every image): the body the deleted Python `gmm_sample`
# entry of each mixture binding ran (the GPU binding's `_gmm_sample_run` over `rebuild_model_run`'s model, the
# host bindings' `gmm_sample_into`), reached with typed words: a = the model's five addresses (weights, means,
# covariances, precisions_chol, log_det_chol), X out (n_samples x d float32), y out (n_samples int32);
# p = k, d, n_iter, converged, n_samples, random_state's low and high 32 bits; f = lower_bound.
comptime MIXTURE_NATIVE_SAMPLE = 9
# Capability bit 0: the fit writes predict(X) itself (`gmm_fit_predict`,
# row N401; the GPU binding only).
comptime MIXTURE_CAP_FIT_PREDICT = 1
# Capability bit 1 (lane vdf-scope-cluster2b): the image has a resident store
# (its transport entry `mixture_store_v1`) and the two resident forms above.
comptime MIXTURE_CAP_DEV_STORE = 2


@fieldwise_init
struct GmmFitRequest(Copyable, Movable):
    """`gmm_fit` / `gmm_fit_predict`: addresses of x and the six caller-sized
    outputs (the order of the deleted Python `gmm_fit` entry), the
    labels output (0: none) and the two option names. `bounds` (w520-s2-audit,
    scikit-learn's `lower_bounds_`; the eleventh address word, a[10]): the
    address of `max(max_iter, 1)` float64 words whose first `n_iter_` receive
    each EM iteration's lower bound (0: none)."""
    var source: Int
    var weights: Int
    var means: Int
    var covariances: Int
    var precisions: Int
    var log_det: Int
    var scalars: Int
    var labels: Int
    var covariance_type: Int
    var init_params: Int
    var rows: Int
    var features: Int
    var components: Int
    var max_iter: Int
    var random_state: Int
    var tol: Float64
    var reg_covar: Float64
    var bounds: Int


@fieldwise_init
struct GmmScoreRequest(Copyable, Movable):
    """The scoring entries' shared prefix (`_rebuild_model`) plus x, the
    output and the row count."""
    var weights: Int
    var means: Int
    var covariances: Int
    var precisions: Int
    var log_det: Int
    var source: Int
    var destination: Int
    var components: Int
    var features: Int
    var n_iter: Int
    var converged: Bool
    var rows: Int
    var lower_bound: Float64


@fieldwise_init
struct GmmDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def fit(self, r: GmmFitRequest) raises -> Int:
        """Returns `n_iter_`."""
        var a: Array[Int, 11] = [r.source, r.weights, r.means, r.covariances, r.precisions, r.log_det,
                                 r.scalars, r.labels, r.covariance_type, r.init_params, r.bounds]
        var p: Array[Int, 5] = [r.rows, r.features, r.components, r.max_iter, r.random_state]
        var f: Array[Float64, 2] = [r.tol, r.reg_covar]
        return native_descriptor_call_fixed(self.entry, MIXTURE_NATIVE_FIT, a, p, f)

    def score(self, operation: Int, r: GmmScoreRequest) raises:
        var a: Array[Int, 7] = [r.weights, r.means, r.covariances, r.precisions, r.log_det,
                                r.source, r.destination]
        var p: Array[Int, 5] = [r.components, r.features, r.n_iter, Int(r.converged), r.rows]
        var f: Array[Float64, 1] = [r.lower_bound]
        _ = native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def fit_store(self, r: GmmFitRequest) raises -> Int:
        """`fit` with `r.source` a resident slot id (MIXTURE_CAP_DEV_STORE). Returns `n_iter_`."""
        var a: Array[Int, 11] = [r.source, r.weights, r.means, r.covariances, r.precisions, r.log_det,
                                 r.scalars, r.labels, r.covariance_type, r.init_params, r.bounds]
        var p: Array[Int, 5] = [r.rows, r.features, r.components, r.max_iter, r.random_state]
        var f: Array[Float64, 2] = [r.tol, r.reg_covar]
        return native_descriptor_call_fixed(self.entry, MIXTURE_NATIVE_FIT_STORE, a, p, f)

    def score_store(self, operation: Int, r: GmmScoreRequest) raises:
        """`score` with `r.source` a resident slot id (MIXTURE_CAP_DEV_STORE)."""
        var a: Array[Int, 7] = [r.weights, r.means, r.covariances, r.precisions, r.log_det,
                                r.source, r.destination]
        var p: Array[Int, 6] = [r.components, r.features, r.n_iter, Int(r.converged), r.rows, operation]
        var f: Array[Float64, 1] = [r.lower_bound]
        _ = native_descriptor_call_fixed(self.entry, MIXTURE_NATIVE_SCORE_STORE, a, p, f)

    def sample(self, r: GmmScoreRequest, labels: Int, seed: UInt64) raises:
        """MIXTURE_NATIVE_SAMPLE: `r.rows` draws keyed by `seed` into X (`r.destination`, rows x features float32)
        and their components into `labels` (rows int32); `r.source` is not read."""
        var a: Array[Int, 7] = [r.weights, r.means, r.covariances, r.precisions, r.log_det,
                                r.destination, labels]
        var p: Array[Int, 7] = [r.components, r.features, r.n_iter, Int(r.converged), r.rows,
                                Int(seed & UInt64(0xFFFFFFFF)), Int(seed >> 32)]
        var f: Array[Float64, 1] = [r.lower_bound]
        _ = native_descriptor_call_fixed(self.entry, MIXTURE_NATIVE_SAMPLE, a, p, f)
