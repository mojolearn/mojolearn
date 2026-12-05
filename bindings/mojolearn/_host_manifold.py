# SPDX-License-Identifier: Apache-2.0
"""CPU inference for saved UMAP embeddings: the manifold family's host class
(moved whole from `_classical_host.py` by lane host-glue-split-1, 2026-11-28;
the shared base is `_host_common.py`). It binds
`mojolearn/host/_mojolearn_umap_host.so` (lane/inference-forecast-umap-pca,
2026-09-15; the metrics host binding's UMAP entries until lane
binding-split-3, 2026-11-28). This module holds no arithmetic.
"""
from . import _host_common as _c
from ._umap_impl import UMAP, _METRICS, _UMAP_FORMAT

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn_umap": "_mojolearn_umap_host",
}
_c.register_basenames(_HOST_BASENAMES)


class HostUMAP(_c._NativeArchiveLoad, _c._HostBound, UMAP):
    """A saved UMAP embedding on the UMAP host binding. `transform`
    answers the GPU's bytes for a row whatever else is asked in the same
    batch: since lane/umap-batch-fix (2026-09-16) a batch of N is the
    concatenation of N batches of one (umap/transform.mojo)."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_transform_training", "_transform_embedding")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (33, 0)
    _mojolearn_member_host = True


_c.publish(HostUMAP=HostUMAP)
# This family's fixed archive metadata (the compiled owner's saved-metric
# admission), then its saved format.
_c.publish_archive(host_archive_umap_metrics=dict(_METRICS))
_c.register_formats({
    _UMAP_FORMAT: {"UMAP": HostUMAP},
})
# The saved embedding has neither predict nor predict_proba.
_c.register_predictions({"HostUMAP": HostUMAP}, _c.no_prediction(("HostUMAP",)))
