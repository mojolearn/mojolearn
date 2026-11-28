# SPDX-License-Identifier: Apache-2.0
"""CPU inference for saved TruncatedSVD and PCA models: the decomposition
family's host classes (moved whole from `_classical_host.py` by lane
host-glue-split-1, 2026-11-28; the shared base is `_host_common.py`). They
bind `mojolearn/host/_mojolearn_decomp_host.so` (the PCA and TruncatedSVD
entries left `_mojolearn_estimators_host.so` for it with lane binding-split-2,
2026-11-28). This module holds no arithmetic.
"""
from . import _host_common as _c
from ._host_common import _CLASSICAL, _native_classical, _native_host_inference_method
from .decomposition import PCA, TruncatedSVD, _PCA_FORMAT, _TSVD_CONTEXT, _TSVD_FORMAT

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn_decomp": "_mojolearn_decomp_host",
}
_c.register_basenames(_HOST_BASENAMES)


class _HostProjection(_c._HostBound):
    __module__ = _c._FACADE

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _c._register_host_inference_class(cls)

    @_native_host_inference_method
    def transform(self, X):
        """Project samples onto the fitted components on the CPU.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples in the original feature space.

        Returns
        -------
        Z : array of shape (n_samples, n_components), float32
            Projected samples, whitened when the fitted PCA requests it.

        Examples
        --------
        >>> reduced = model.transform(X)
        """
        return _native_classical(self, "host_infer_transform", (X,), _CLASSICAL)

    @_native_host_inference_method
    def inverse_transform(self, X):
        """Reconstruct projected samples in the original feature space.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)
            Samples in the fitted component space.

        Returns
        -------
        X_original : array of shape (n_samples, n_features), float32
            Reconstructed samples, undoing PCA whitening when requested.

        Examples
        --------
        >>> reconstructed = model.inverse_transform(reduced)
        """
        return _native_classical(self, "host_infer_inverse_transform", (X,), _CLASSICAL)


class HostTruncatedSVD(_c._NativeArchiveLoad, _HostProjection, TruncatedSVD):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("components_", "singular_values_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (31, 1)
    _mojolearn_member_host = True


class HostPCA(_c._NativeArchiveLoad, _HostProjection, PCA):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("components_", "mean_", "singular_values_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (31, 0)
    _mojolearn_member_host = True


_c.publish(_HostProjection=_HostProjection, HostTruncatedSVD=HostTruncatedSVD, HostPCA=HostPCA)
_c.register_formats({
    _TSVD_FORMAT: {"TruncatedSVD": HostTruncatedSVD},
    _PCA_FORMAT: {"PCA": HostPCA},
})

# Import-time connection of this family's complete explicit CPU prediction owner.
_entries = _c._CLASSICAL["host_inference_context"]["host_inference_entries"]
# lane binding-split-2: this family's binary only. `py2mojo_rows` and `py2mojo_linear_flags` (the
# estimators host's) are recorded by `_host_linear`; no compiled owner reads them from this table.
_c.host_entries("_mojolearn_decomp_host", (  # glue: fixed CPU prediction ABI
    "tsvd_transform", "tsvd_native_api_v1", "pca_transform", "inverse_transform", "pca_whiten_transform",
    "pca_whiten_inverse_transform"))
# Import connection only: the compiled TSVD owner uses this CPU image
# directly; fitting no longer calls the Python _HostBound._bind method.
if _entries.get("tsvd_native_api_v1") is not None:
    _TSVD_CONTEXT["tsvd_host_factory"] = _entries["tsvd_native_api_v1"]
del _entries
_c.register_inference({HostPCA: "pca", HostTruncatedSVD: "tsvd"}, (HostPCA, HostTruncatedSVD))

# The saved projections have neither predict nor predict_proba.
_c.register_predictions({"HostTruncatedSVD": HostTruncatedSVD, "HostPCA": HostPCA},
                        _c.no_prediction(("HostTruncatedSVD", "HostPCA")))
