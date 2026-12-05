# SPDX-License-Identifier: Apache-2.0
"""CPU solves for saved Cholesky factors: the linear algebra family's host
class (moved whole from `_classical_host.py` by lane host-glue-split-1,
2026-11-28; the shared base is `_host_common.py`). `HostCholesky` solves on
`mojolearn/host/_mojolearn_linalg_host.so` (lane/inference-embedding-ivf-cholesky,
2026-09-15). This module holds no arithmetic.
"""
from . import _backend
from . import _host_common as _c
from ._cholesky_impl import _CHOLESKY_FORMAT, Cholesky

_LINALG_HOST_BASENAME = "_mojolearn_linalg_host"


class HostCholesky(_c._NativeArchiveLoad, Cholesky):
    """`Cholesky` bound to `_mojolearn_linalg_host` on any box, a GPU box
    included, so a GPU factor and a CPU solve can be compared in one
    process (`mojolearn.host_model` returns this for a saved factor).
    IDENTICAL only. (It lived in `_cholesky_impl` until cpu-gpu-cleanup
    c-linear, 2026-10-02: a GPU-path module never loads a host binding.)"""
    __module__ = _c._FACADE

    _HOST_INFERENCE_ONLY = True

    def _door(self):
        mode = getattr(self, "numeric_mode", None)
        if mode is not None and mode != "identical":
            raise ValueError(
                f"mojolearn: HostCholesky runs IDENTICAL only on the host; this "
                f"factor was saved {mode!r}"
            )
        return _backend.load_host_module(_LINALG_HOST_BASENAME), "linalg_numeric_mode"

    def vendor_used(self):
        return "cpu"


_c.publish(HostCholesky=HostCholesky, _LINALG_HOST_BASENAME=_LINALG_HOST_BASENAME)
_c.register_formats({
    # A saved Cholesky factor (lane/inference-embedding-ivf-cholesky,
    # 2026-09-15): `HostCholesky` solves on `_mojolearn_linalg_host`.
    _CHOLESKY_FORMAT: {"Cholesky": HostCholesky},
})
# The saved factor has neither predict nor predict_proba.
_c.register_predictions({"HostCholesky": HostCholesky}, _c.no_prediction(("HostCholesky",)))
