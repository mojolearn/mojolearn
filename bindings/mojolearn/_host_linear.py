# SPDX-License-Identifier: Apache-2.0
"""CPU inference for saved LinearRegression, Ridge and LogisticRegression
models: the linear family's host classes (moved whole from
`_classical_host.py` by lane host-glue-split-1, 2026-11-28; the shared base is
`_host_common.py`).

`host_model(path)` returns an instance of a HOST SUBCLASS of the class that
wrote the file: the same Python `predict`, `predict_proba` or
`decision_function` as the GPU class, with ONE difference, `_bind` answers
`mojolearn/host/_mojolearn_estimators_host.so` instead of the GPU set. This
module holds no arithmetic.
"""
from types import BuiltinFunctionType

from . import _backend, _native_classical_bridge
from . import _host_common as _c
from ._host_common import _CLASSICAL, _native_classical, _native_host_inference_method
from ._native_host_archive_predict import X as _X, call as _call
from .linear_model import (
    LinearRegression, LogisticRegression, Ridge, _LINEAR_FORMAT, _LOGISTIC_FORMAT, _LR_CONTEXT,
)

_HOST_BASENAME = "_mojolearn_estimators_host"
#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn_estimators": "_mojolearn_estimators_host",
}
_c.register_basenames(_HOST_BASENAMES)


def binary_path():
    """The binary `host_model` loads for the five classical estimators, or
    would load."""
    return _backend.host_module_path(_HOST_BASENAME)


class HostLinearRegression(_c._HostBound, LinearRegression):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("coef_",)
    # Its own member mark (lane mf-iterimp3b, 2026-11-23): a meta-estimator fits and predicts it as a native
    # member (core/member_abi.mojo). No HOST-ONLY word: bindings/mojolearn/_native_msel_dispatch.py registers
    # it with the explicit CPU context (`classical_host_context`, every mode bound to the CPU tables), which
    # the linear member admission reads; the word would let `_connect_host_members` register it from the
    # public plan first.
    _mojolearn_member = (0, 0)

    def vendor_used(self):
        """The backend this model runs on: always ``'cpu'``."""
        return _native_classical(self, "vendor_used", (), _CLASSICAL)

    def model_sha256(self):
        """SHA-256 over the saved coefficient bytes, for a report to name the
        model it predicted with."""
        return _native_classical(self, "model_sha256", (), _CLASSICAL)


class HostRidge(_c._HostBound, Ridge):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("coef_",)
    # Its own member mark (lane mf-iterimp3b, 2026-11-23): a meta-estimator fits and predicts it as a native
    # member (core/member_abi.mojo). No HOST-ONLY word: bindings/mojolearn/_native_msel_dispatch.py registers
    # it with the explicit CPU context (`classical_host_context`, every mode bound to the CPU tables), which
    # the linear member admission reads; the word would let `_connect_host_members` register it from the
    # public plan first.
    _mojolearn_member = (0, 1)

    def vendor_used(self):
        """The backend this model runs on: always ``'cpu'``."""
        return _native_classical(self, "vendor_used", (), _CLASSICAL)

    def model_sha256(self):
        """SHA-256 over the saved coefficient bytes, for a report to name the
        model it predicted with."""
        return _native_classical(self, "model_sha256", (), _CLASSICAL)


class HostLogisticRegression(_c._NativeArchiveLoad, _c._HostBound, LogisticRegression):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_w",)
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (1, 0)
    _mojolearn_member_host = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _c._register_host_inference_class(cls)

    @_native_host_inference_method
    def decision_function(self, X):
        """Return fitted linear class scores on the CPU.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples with the fitted feature count.

        Returns
        -------
        scores : float32 array of shape (n_samples,) or (n_samples, n_classes)
            One score per binary sample or one score per class otherwise.

        Examples
        --------
        >>> scores = model.decision_function(X)
        """
        return _native_classical(self, "host_infer_decision_function", (X,), _CLASSICAL)

    @_native_host_inference_method
    def predict(self, X):
        """Return fitted class labels for samples on the CPU.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples with the fitted feature count.

        Returns
        -------
        labels : array or list of length n_samples
            Integer labels use int64, real labels float64; other labels use a
            list. Binary positive scores select the second class; multiclass
            score ties select the first matching class.

        Examples
        --------
        >>> labels = model.predict(X)
        """
        return _native_classical(self, "host_infer_predict", (X,), _CLASSICAL)

    @_native_host_inference_method
    def predict_proba(self, X):
        """Return class probabilities in fitted class order on the CPU.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples with the fitted feature count.

        Returns
        -------
        probabilities : float64 array of shape (n_samples, n_classes)
            The binary sigmoid or multiclass softmax of the fitted scores.

        Examples
        --------
        >>> probabilities = model.predict_proba(X)
        """
        return _native_classical(self, "host_infer_predict_proba", (X,), _CLASSICAL)

    @_native_host_inference_method
    def predict_log_proba(self, X):
        """Return natural logarithms of class probabilities on the CPU.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples with the fitted feature count.

        Returns
        -------
        log_probabilities : float64 array of shape (n_samples, n_classes)
            Natural log probabilities, with negative infinity for exact zero.

        Examples
        --------
        >>> log_probabilities = model.predict_log_proba(X)
        """
        return _native_classical(self, "host_infer_predict_log_proba", (X,), _CLASSICAL)


def _host_fit_helpers():
    """The CPU x_linear binary the explicit host LinearRegression and Ridge
    fit with (TSQR, weighted ridge); an unbuilt one is passed as its
    ImportError, refused when a fit needs it. The TSQR table is the x_linear
    binary's own (lane untangle-loads-2, 2026-12-02): the decomposition host
    binary is no longer loaded here."""
    try:
        return _backend.load_host_module("_mojolearn_x_linear_host")
    except ImportError as error:
        return error


# The explicit host classes run through the same compiled owner as
# LinearRegression and Ridge, with their CPU identical binding.
_native_classical_bridge.connect_host_public(HostRidge, HostLinearRegression, _CLASSICAL, _host_fit_helpers())
# The saved-model contexts are copies of `_CLASSICAL` taken at `_host_common`'s
# import; the one registry made this connection before those copies, so its
# context is entered in each of them.
if "classical_host_context" in _CLASSICAL:
    _c.publish_archive(classical_host_context=_CLASSICAL["classical_host_context"])

_c.publish(HostLinearRegression=HostLinearRegression, HostRidge=HostRidge,
           HostLogisticRegression=HostLogisticRegression)

# The compiled owner's multiclass admission of a saved LogisticRegression
# reads whether the CPU binding exports the softmax (fixed at import).
try:
    _softmax = getattr(_backend.load_host_module(_HOST_BASENAME), "qn_softmax", None)
except ImportError:
    _softmax = None
_c.publish_archive(host_archive_has_softmax=isinstance(_softmax, BuiltinFunctionType))
del _softmax

_c.register_formats({
    _LINEAR_FORMAT: {"LinearRegression": HostLinearRegression, "Ridge": HostRidge},
    # files saved before format 2 (one target, the same layout under the old name)
    "mojolearn-linear-1": {"LinearRegression": HostLinearRegression, "Ridge": HostRidge},
    _LOGISTIC_FORMAT: {"LogisticRegression": HostLogisticRegression},
})

# HostLogisticRegression fits and scores through LogisticRegression's native
# owner with fixed CPU entries; its score predicts through the classical host
# inference owner, as its predict does.
from ._native_logistic_bridge import connect_host as _connect_logistic_host  # noqa: E402
try:
    _logistic_host = _backend.load_host_module(_HOST_BASENAME)
except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as _logistic_host_error:
    _logistic_host = _logistic_host_error
_connect_logistic_host(HostLogisticRegression, _LR_CONTEXT, _logistic_host, _CLASSICAL)

# Import-time connection of this family's complete explicit CPU prediction owner.
_c.host_entries(_HOST_BASENAME, (  # glue: fixed CPU prediction ABI
    "logistic_native_api_v1", "qn_decision_function", "qn_predict_binary", "qn_sigmoid", "qn_softmax", "qn_proba",
    "py2mojo_rows", "py2mojo_linear_flags"))
_c.register_inference({HostLogisticRegression: "logistic"}, (HostLogisticRegression,))

# Connect after the host inference descriptor is installed, preserving the
# explicit CPU owner's attribute layout even in a package with GPU bindings.
from ._native_logistic_bridge import connect_public as _connect_logistic_public  # noqa: E402
_connect_logistic_public(HostLogisticRegression, _LR_CONTEXT, install=False)

# Complete fixed recipes are connected only after every host owner and class
# descriptor above has finished setup. Public prediction performs no imports.
# The old nested public call of the two linear schemas was package-internal and
# returned its native float32 result. Preserve that explicitly, not by frame depth.
_c.register_predictions(
    {"HostLinearRegression": HostLinearRegression, "HostRidge": HostRidge,
     "HostLogisticRegression": HostLogisticRegression},
    {"HostLinearRegression": (_call(_native_classical, "predict_score", _CLASSICAL, _X), None),
     "HostRidge": (_call(_native_classical, "predict_score", _CLASSICAL, _X), None),
     "HostLogisticRegression": (_call(_native_classical, "archive_infer_predict", _CLASSICAL, _X),
                                _call(_native_classical, "archive_infer_predict_proba", _CLASSICAL, _X))})
