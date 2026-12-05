# SPDX-License-Identifier: Apache-2.0
"""CPU inference for saved ElasticNet and Lasso models: the coordinate
descent family's host classes (moved whole from `_classical_host.py` by lane
host-glue-split-1, 2026-11-28; the shared base is `_host_common.py`). Their
saved-model entry (`cd_predict`) is served by the solver host binding, which
ships (lane binding-split-2, 2026-11-28; the estimators host binding served a
copy of it from lane/inference-linear-svm, 2026-09-15, while the training
binding did not ship). This module holds no arithmetic.
"""
from . import _host_common as _c
from ._host_common import _CLASSICAL, _native_classical, _native_host_inference_method
from ._native_host_archive_predict import X as _X, call as _call
from ._solver_impl import ElasticNet, Lasso, _CD_FORMAT

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn_solver": "_mojolearn_solver_host",
}
_c.register_basenames(_HOST_BASENAMES)


class _HostCD(_c._HostBound):
    __module__ = _c._FACADE
    _BINDING = "_mojolearn_solver"
    _HOST_ARRAYS = ("coef_",)


    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _c._register_host_inference_class(cls)

    def _solver(self):
        return self._bind(self._BINDING)


    @_native_host_inference_method
    def predict(self, X):
        """Predict responses with the fitted coefficients and intercept.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input rows with the fitted number of features.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            Predicted responses, published as float64 values.

        Examples
        --------
        >>> predictions = model.predict([[1.0, 2.0]])
        """
        return _native_classical(self, "host_infer_predict", (X,), _CLASSICAL)


class HostElasticNet(_c._NativeArchiveLoad, _HostCD, ElasticNet):
    __module__ = _c._FACADE
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (4, 0)
    _mojolearn_member_host = True


class HostLasso(_c._NativeArchiveLoad, _HostCD, Lasso):
    __module__ = _c._FACADE
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (4, 1)
    _mojolearn_member_host = True


_c.publish(_HostCD=_HostCD, HostElasticNet=HostElasticNet, HostLasso=HostLasso)
_c.register_formats({
    _CD_FORMAT: {"ElasticNet": HostElasticNet, "Lasso": HostLasso},
})

# Import-time connection of this family's complete explicit CPU prediction owner.
# lane binding-split-2: this family's binary only. `py2mojo_rows` and `py2mojo_linear_flags` (the
# estimators host's) are recorded by `_host_linear`; no compiled owner reads them from this table.
_c.host_entries("_mojolearn_solver_host", ("cd_predict",))  # glue: fixed CPU prediction ABI
_c.register_inference({HostElasticNet: "cd", HostLasso: "cd"}, (HostElasticNet, HostLasso))

# Complete fixed recipes, after the class descriptors above have finished setup.
_c.register_predictions(
    {"HostElasticNet": HostElasticNet, "HostLasso": HostLasso},
    {"HostElasticNet": (_call(_native_classical, "archive_infer_predict", _CLASSICAL, _X), None),
     "HostLasso": (_call(_native_classical, "archive_infer_predict", _CLASSICAL, _X), None)})
