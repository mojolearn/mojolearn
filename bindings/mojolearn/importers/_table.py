# SPDX-License-Identifier: Apache-2.0
"""The operations a model import supports (``mojolearn.importers.supported_ops``)
and the session shape of a model value. The lowering itself is
autograd/import_lower.mojo; its table of ops and checks is the one listed here."""
from __future__ import annotations

# (op, the subset the import supports): the table mojolearn.importers.supported_ops() returns, GENERATED from
# core/schema/imports/onnx_ops.json (tools/ops/gen_import_formats.py; lane FORMATS): no hand-written copy here.
from .._import_formats import SUPPORTED_OPS  # noqa: F401  (read by importers/_native_reader_bridge.py)


def session_shape(shape):
    """The shape a session holds for a model value: a session tensor has at
    least two axes, so a scalar is ``(1, 1)`` and a ``[n]`` vector ``(1, n)``
    (NumPy broadcasting pads on the left the same way)."""
    return _READER_NATIVE("session_shape", shape, None, _READER_CONTEXT)
