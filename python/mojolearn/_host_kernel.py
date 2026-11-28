# SPDX-License-Identifier: Apache-2.0
"""CPU inference for saved SVC, SVR, KernelRidge, Nystroem, RBFSampler,
GaussianProcessRegressor and GaussianProcessClassifier models: the kernel
family's host classes (moved whole from `_classical_host.py` by lane
host-glue-split-1, 2026-11-28; the shared base is `_host_common.py`).

SVC and SVR bind the svm host binding (`svc_predict`, `svr_predict`), the
kernel methods the kernel methods host binding (lane binding-split-2,
2026-11-28; the estimators host binding until then) and the Gaussian processes their inference-only binding. This
module holds no arithmetic.
"""
import os
from types import BuiltinFunctionType, MethodType

from . import _backend, _gp_impl, _gpc_impl, _native_classical_bridge
from . import _host_common as _c
from ._host_common import _CLASSICAL, _native_classical, _native_host_inference_method
from ._native_host_archive_predict import X as _X, call as _call, constant as _constant
from ._gp_impl import GaussianProcessRegressor, _GP_FORMAT
from ._gpc_impl import _GPC_FORMAT, GaussianProcessClassifier
from ._svm_impl import (
    SVC, SVR, _SVC_FORMAT, _SVC_KERNELS, _SVC_REFUSED_KERNELS, _SVR_FORMAT, _SVR_REFUSED_KERNELS,
)
from .kernel_methods import (
    KernelRidge, Nystroem, RBFSampler, _KERNEL_RIDGE_FORMAT, _NYSTROEM_FORMAT,
    _RBF_SAMPLER_FORMAT,
)

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`). The kernel methods'
#: saved-model entries (`kernel_ridge_predict`, `nystroem_transform`,
#: `rbf_sampler_transform`) are served by the kernel methods host binding, which
#: ships (lane binding-split-2, 2026-11-28; the estimators host binding served
#: copies of them from lane/inference-linear-svm, 2026-09-15, while the training
#: binding did not ship).
_HOST_BASENAMES = {
    "_mojolearn_svm": "_mojolearn_svm_host",
    "_mojolearn": "_mojolearn_core_host",
    # The inference-only binding a wheel ships, never the reference one, so
    # a GPU box checks the binary a CPU-only install runs.
    "_mojolearn_gp": "_mojolearn_gp_infer_host",
    "_mojolearn_kernel_methods": "_mojolearn_kernel_methods_host",
}
_c.register_basenames(_HOST_BASENAMES)


class HostSVC(_c._NativeArchiveLoad, _c._HostBound, SVC):
    """Evaluate a saved support vector classifier on the CPU."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("dual_coef_", "support_vectors_", "intercept_")
    # Its own member mark and the HOST-ONLY word (lane mf-cal3b, 2026-11-23): a meta-estimator fits and
    # predicts it as a native member (core/member_abi.mojo) on the host image its own fit binds
    # (`_bind`), never the device one; bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (6, 0)
    _mojolearn_member_host = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # glue: ordinary subclass layout is recorded only at class definition.
        context = _CLASSICAL.get("host_inference_context")
        if context is not None:
            context["classical_public_layouts"][cls] = _native_classical_bridge._layout(
                cls, context["host_svc_attribute_descriptor"])

    @_native_host_inference_method
    def decision_function(self, X):
        """Return binary margins or multiclass one-vs-one/one-vs-rest scores.

        Parameters
        ----------
        X : array-like or sparse matrix
            Query samples; precomputed kernels use training rows as columns.

        Returns
        -------
        array-like
            One margin per binary query, or the configured multiclass scores.

        Examples
        --------
        >>> margins = model.decision_function(X)
        """
        return _native_classical(self, "host_infer_decision_function", (X,), _CLASSICAL)

    @_native_host_inference_method
    def predict(self, X):
        """Return fitted class labels for each query sample.

        Parameters
        ----------
        X : array-like or sparse matrix
            Query samples; precomputed kernels use training rows as columns.

        Returns
        -------
        array-like or list
            Predicted labels, using the configured multiclass tie rule.

        Examples
        --------
        >>> labels = model.predict(X)
        """
        return _native_classical(self, "host_infer_predict", (X,), _CLASSICAL)

    @_native_host_inference_method
    def predict_proba(self, X):
        """Return calibrated class probabilities when probability=True.

        Parameters
        ----------
        X : array-like or sparse matrix
            Query samples; precomputed kernels use training rows as columns.

        Returns
        -------
        array-like of shape (n_samples, n_classes)
            Float64 probabilities in fitted class order.

        Examples
        --------
        >>> probabilities = model.predict_proba(X)
        """
        return _native_classical(self, "host_infer_predict_proba", (X,), _CLASSICAL)

    @_native_host_inference_method
    def predict_log_proba(self, X):
        """Return natural logarithms of calibrated class probabilities.

        Parameters
        ----------
        X : array-like or sparse matrix
            Query samples; precomputed kernels use training rows as columns.

        Returns
        -------
        array-like of shape (n_samples, n_classes)
            Float64 log probabilities; available when probability=True.

        Examples
        --------
        >>> log_probabilities = model.predict_log_proba(X)
        """
        return _native_classical(self, "host_infer_predict_log_proba", (X,), _CLASSICAL)


class HostSVR(_c._NativeArchiveLoad, _c._HostBound, SVR):
    """Predict regression targets from a saved support vector model on the CPU."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("dual_coef_", "support_vectors_", "intercept_")
    # Its own member mark and the HOST-ONLY word (lane mf-cal3b, 2026-11-23): a meta-estimator fits and
    # predicts it as a native member (core/member_abi.mojo) on the host image its own fit binds
    # (`_bind`), never the device one; bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (6, 1)
    _mojolearn_member_host = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # glue: ordinary subclass layout is recorded only at class definition.
        context = _CLASSICAL.get("host_inference_context")
        if context is not None:
            context["classical_public_layouts"][cls] = _native_classical_bridge._layout(
                cls, context["host_svr_attribute_descriptor"])

    @_native_host_inference_method
    def predict(self, X):
        """Return support vector regression predictions on the CPU.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_samples, n_features)
            Query samples. A precomputed kernel uses one column per fitted
            training sample, in the original training order.

        Returns
        -------
        predictions : array of shape (n_samples,)
            Weighted support-vector kernel values plus the fitted intercept.

        Examples
        --------
        >>> predictions = model.predict(X)
        """
        return _native_classical(self, "host_infer_predict", (X,), _CLASSICAL)


class HostGaussianProcessRegressor(_c._NativeArchiveLoad, _c._HostBound, GaussianProcessRegressor):
    """The predictive mean and std of a saved GaussianProcessRegressor through
    the inference-only gp binding; normalize_y's scale-back is the GPU
    class's own `predict`."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("X_train_", "L_", "alpha_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (23, 0)
    _mojolearn_member_host = True


#: GaussianProcessClassifier's host bindings (moved from `_gpc_impl` by
#: lane/cgr-kernel so the GPU class never names host code).
_GPC_HOST_BASENAME = "_mojolearn_gp_host"
#: The inference-only gp binding a wheel ships (the neighbors and density
#: inference lane, 2026-09-15): `gpc_predict` with no Laplace fit. A saved
#: classifier predicts through it when it is built (every wheel), and
#: through the reference binding otherwise (a source build of the routed
#: families, as the CPU identity gate makes).
_GPC_HOST_INFERENCE_BASENAME = "_mojolearn_gp_infer_host"

class HostGaussianProcessClassifier(_c._NativeArchiveLoad, GaussianProcessClassifier):
    """`GaussianProcessClassifier` bound to `_mojolearn_gp_infer_host` (or,
    when only the reference set is built, `_mojolearn_gp_host`) on any box,
    a GPU box included, so a GPU fit and a CPU prediction compare in one
    process (`mojolearn.host_model` returns this for a saved classifier).
    IDENTICAL only."""
    __module__ = _c._FACADE

    _HOST_INFERENCE_ONLY = True
    # Its own member mark and the HOST-ONLY word (lane mf-cal3b, 2026-11-23): a meta-estimator fits it as a
    # native member on the image `_bind` returns (providers/python/gp_public_lifecycle_pyapi_door.mojo
    # `gp_host_class_binding`), so a member fit on the inference-only image refuses in the words its own fit
    # raises there, and on the reference image fits as its own fit does.
    _mojolearn_member = (23, 1)
    _mojolearn_member_host = True

    def _bind(self, name=None):
        name = name or self._BINDING
        if name != self._BINDING:
            raise ImportError(
                f"mojolearn: the host {type(self).__name__} serves {self._BINDING} only, not {name}"
            )
        mode = getattr(self, "numeric_mode", None)
        if mode is not None and mode != "identical":
            raise ValueError(
                f"mojolearn: {type(self).__name__} runs IDENTICAL only on the host; "
                f"this model was saved {mode!r}"
            )
        if os.path.exists(_backend.host_module_path(_GPC_HOST_INFERENCE_BASENAME)):
            return _backend.load_host_module(_GPC_HOST_INFERENCE_BASENAME)
        return _backend.load_host_module(_GPC_HOST_BASENAME)

    def vendor_used(self):
        return "cpu"


class _HostKernelMethod(_c._HostBound):
    """Saved kernel models on the host, with native parameter validation."""
    __module__ = _c._FACADE

    _BINDING = "_mojolearn_kernel_methods"

    def __init_subclass__(cls, **kwargs):
        # glue: register ordinary subclass layouts only at class definition
        super().__init_subclass__(**kwargs)
        _c._register_host_inference_class(cls)


class HostKernelRidge(_c._NativeArchiveLoad, _HostKernelMethod, KernelRidge):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("X_fit_", "dual_coef_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (7, 0)
    _mojolearn_member_host = True

    @_native_host_inference_method
    def predict(self, X):
        """Predict responses for dense or sparse rows using the fitted kernel.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_queries, n_features)
            Query rows with the fitted number of features.

        Returns
        -------
        predictions : ndarray
            Float64 responses, one-dimensional for a single fitted target.

        Examples
        --------
        >>> predictions = model.predict([[1.0, 2.0]])
        """
        return _native_classical(self, "host_infer_predict", (X,), _CLASSICAL)


class HostNystroem(_c._NativeArchiveLoad, _HostKernelMethod, Nystroem):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("components_", "component_indices_", "normalization_",
                    "eigenvalues_", "eigenvectors_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (8, 0)
    _mojolearn_member_host = True

    @_native_host_inference_method
    def transform(self, X):
        """Map dense or sparse rows to the fitted approximate kernel features.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_rows, n_features)
            Rows with the fitted number of features.

        Returns
        -------
        features : ndarray of shape (n_rows, n_components)
            Float32 approximate kernel features.

        Examples
        --------
        >>> features = model.transform([[1.0, 2.0]])
        """
        return _native_classical(self, "host_infer_transform", (X,), _CLASSICAL)


class HostRBFSampler(_c._NativeArchiveLoad, _c._HostBound, RBFSampler):
    __module__ = _c._FACADE
    _BINDING = "_mojolearn_kernel_methods"
    _HOST_ARRAYS = ("random_weights_", "random_offset_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (8, 1)
    _mojolearn_member_host = True

    def __init_subclass__(cls, **kwargs):
        # glue: register ordinary subclass layouts only at class definition
        super().__init_subclass__(**kwargs)
        _c._register_host_inference_class(cls)

    @_native_host_inference_method
    def transform(self, X):
        """Map dense or sparse rows to the fitted random Fourier features.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_rows, n_features)
            Rows with the fitted number of features.

        Returns
        -------
        features : ndarray of shape (n_rows, n_components)
            Float32 random Fourier features.

        Examples
        --------
        >>> features = model.transform([[1.0, 2.0]])
        """
        return _native_classical(self, "host_infer_transform", (X,), _CLASSICAL)


_c.publish(HostSVC=HostSVC, HostSVR=HostSVR, HostGaussianProcessRegressor=HostGaussianProcessRegressor,
           HostGaussianProcessClassifier=HostGaussianProcessClassifier, _HostKernelMethod=_HostKernelMethod,
           HostKernelRidge=HostKernelRidge, HostNystroem=HostNystroem, HostRBFSampler=HostRBFSampler,
           _GPC_HOST_BASENAME=_GPC_HOST_BASENAME, _GPC_HOST_INFERENCE_BASENAME=_GPC_HOST_INFERENCE_BASENAME)

# This family's fixed archive metadata (the compiled owner's saved-option
# admission of its formats), then its saved formats.
try:
    _svc_layout = getattr(_backend.load_host_module("_mojolearn_svm_host"), "svc_ovo_layout", None)
except ImportError:
    _svc_layout = None
_c.publish_archive(host_archive_svm_kernels=dict(_SVC_KERNELS),
                   host_archive_svm_refused=dict(_SVC_REFUSED_KERNELS),
                   host_archive_svr_refused=dict(_SVR_REFUSED_KERNELS),
                   host_archive_svc_layout=_svc_layout,
                   host_archive_gp_saved_kernel=_gp_impl._SavedKernel,
                   host_archive_gpc_saved_kernel=_gpc_impl._SavedKernel,
                   host_archive_binary_laplace=_gpc_impl._BinaryLaplace)
del _svc_layout
_c.register_formats({
    _KERNEL_RIDGE_FORMAT: {"KernelRidge": HostKernelRidge},
    _NYSTROEM_FORMAT: {"Nystroem": HostNystroem},
    _RBF_SAMPLER_FORMAT: {"RBFSampler": HostRBFSampler},
    _SVC_FORMAT: {"SVC": HostSVC},
    _GP_FORMAT: {"GaussianProcessRegressor": HostGaussianProcessRegressor},
    _SVR_FORMAT: {"SVR": HostSVR},
    # A saved GaussianProcessClassifier (lane/gaussian-process-classifier,
    # 2026-09-15): predicts on `_mojolearn_gp_infer_host` when it is built,
    # else on `_mojolearn_gp_host`.
    _GPC_FORMAT: {"GaussianProcessClassifier": HostGaussianProcessClassifier},
})


# Import-time connection of this family's complete explicit CPU prediction owners.
def _connect_host_inference():
    from ._native_host_owner import _binding
    # lane binding-split-2: this family's binary only. `py2mojo_rows` and `py2mojo_linear_flags` (the
    # estimators host's) are recorded by `_host_linear`; no compiled owner reads them from this table.
    _c.host_entries("_mojolearn_kernel_methods_host", (  # glue: fixed CPU prediction ABI
        "kernel_ridge_predict", "nystroem_transform", "rbf_sampler_transform"))
    _c.host_entries("_mojolearn_svm_host", ("svr_predict", "svc_predict", "svc_pair_epilogue", "svc_dual_gemv"))  # glue: fixed CPU prediction ABI
    _c.register_inference({HostKernelRidge: "kernel_ridge", HostNystroem: "nystroem", HostRBFSampler: "rbf_sampler",
                           HostSVR: "svr", HostSVC: "svc"},
                          (HostKernelRidge, HostNystroem, HostRBFSampler))
    context = _CLASSICAL["host_inference_context"]
    from ._host_import_aliases import connect_owners  # the kernel family owner, at this module's import (lane host-owner-load-1)
    connect_owners("_mojolearn_runtime_family_host")
    module = _binding()._module
    # SVR's existing coef_ property is computed natively rather than invoking
    # its Python descriptor. Every other attribute keeps the ordinary schema.
    svr_attribute = module.host_svr_attribute_call
    if not isinstance(svr_attribute, BuiltinFunctionType):
        raise TypeError("explicit CPU SVR attributes require a native binding entry")
    svr_descriptor = module.classical_attribute_descriptor(MethodType(svr_attribute, context))
    context.update(host_svr_attribute_descriptor=svr_descriptor,
                   host_svr_coefficient_property=vars(SVR)["coef_"])
    HostSVR.__getattribute__ = svr_descriptor
    context["classical_public_layouts"][HostSVR] = _native_classical_bridge._layout(HostSVR, svr_descriptor)
    svc_attribute = module.host_svc_attribute_call
    if not isinstance(svc_attribute, BuiltinFunctionType):
        raise TypeError("explicit CPU SVC attributes require a native binding entry")
    svc_descriptor = module.classical_attribute_descriptor(MethodType(svc_attribute, context))
    context.update(host_svc_attribute_descriptor=svc_descriptor,
                   host_svc_coefficient_property=vars(SVC)["coef_"],
                   host_svc_probability_methods={name: vars(HostSVC)[name]
                       for name in ("predict_proba", "predict_log_proba")})
    HostSVC.__getattribute__ = svc_descriptor
    context["classical_public_layouts"][HostSVC] = _native_classical_bridge._layout(HostSVC, svc_descriptor)


_connect_host_inference()
del _connect_host_inference

# Complete fixed recipes are connected only after every host owner and class
# descriptor above has finished setup. Public prediction performs no imports.
_gp_host = _c.load_binding(_HOST_BASENAMES[HostGaussianProcessRegressor._BINDING])
_gpc_host = _c.load_binding(_GPC_HOST_INFERENCE_BASENAME
                            if os.path.exists(_backend.host_module_path(_GPC_HOST_INFERENCE_BASENAME))
                            else _GPC_HOST_BASENAME)
# The GP classifier's label gather: the core host binding exports the
# exact gather_i64/gather_f64 the GPU base binding does, so a saved
# classifier decodes on the CPU without a binding proxy.
_gpc_core = _c.load_binding(_HOST_BASENAMES["_mojolearn"])
_c.register_predictions(
    {"HostSVC": HostSVC, "HostSVR": HostSVR, "HostKernelRidge": HostKernelRidge, "HostNystroem": HostNystroem,
     "HostRBFSampler": HostRBFSampler, "HostGaussianProcessRegressor": HostGaussianProcessRegressor,
     "HostGaussianProcessClassifier": HostGaussianProcessClassifier},
    {"HostKernelRidge": (_call(_native_classical, "archive_infer_predict", _CLASSICAL, _X), None),
     "HostSVR": (_call(_native_classical, "archive_infer_predict", _CLASSICAL, _X), None),
     "HostSVC": (_call(_native_classical, "archive_infer_predict", _CLASSICAL, _X),
                 _call(_native_classical, "archive_infer_predict_proba", _CLASSICAL, _X)),
     "HostNystroem": (None, None),
     "HostRBFSampler": (None, None),
     "HostGaussianProcessRegressor": (
         _call(_gp_impl._NATIVE, "family_gp_gpr_predict", _gp_impl._NATIVE_CONTEXT,
               _constant(_gp_host), _X, _constant(False), _constant(False)), None),
     "HostGaussianProcessClassifier": (
         _call(_gpc_impl._NATIVE, "family_gp_gpc_predict", _gpc_impl._NATIVE_CONTEXT,
               _constant(_gpc_host), _constant(_gpc_core), _X),
         _call(_gpc_impl._NATIVE, "family_gp_gpc_predict_proba", _gpc_impl._NATIVE_CONTEXT, _constant(_gpc_host), _X))},
    (_gp_host, _gpc_host, _gpc_core))
del _gp_host, _gpc_host, _gpc_core
