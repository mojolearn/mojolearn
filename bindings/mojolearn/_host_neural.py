# SPDX-License-Identifier: Apache-2.0
"""CPU lookup for saved embedding tables: the neural family's host class
(moved whole from `_classical_host.py` by lane host-glue-split-1, 2026-11-28;
the shared base is `_host_common.py`). `HostEmbedding` inherits `Embedding`,
whose module connects the layer's native owner into the training optimizer
at ITS import (`embedding.py`): that neural import is paid by this module's
importers only, where every host importer paid it before. This module holds
no arithmetic.
"""
from . import _host_common as _c
from .embedding import Embedding, _EMBEDDING_FORMAT

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn_embedding": "_mojolearn_embedding_infer_host",
}
_c.register_basenames(_HOST_BASENAMES)


class HostEmbedding(_c._NativeArchiveLoad, _c._HostBound, Embedding):
    """A saved embedding table on the lookup inference binding, which
    exports `embedding_forward` and no backward."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("weight",)


_c.publish(HostEmbedding=HostEmbedding)
_c.register_formats({
    _EMBEDDING_FORMAT: {"Embedding": HostEmbedding},
})
# The saved table has neither predict nor predict_proba.
_c.register_predictions({"HostEmbedding": HostEmbedding}, _c.no_prediction(("HostEmbedding",)))
