# SPDX-License-Identifier: Apache-2.0
"""The compiled classical owner and its context, held by no family (lane
host-glue-finish-1, 2026-11-28).

`_native_classical` (the owner's one entry, `classical_native_call`) and
`_CLASSICAL` (the context every call passes) serve every family: each
family's saved-model load, CPU inference and model hash is one call of this
entry with this context, and the host saved-model contexts are copies of it
(`_host_common`). They were made at the end of `linear_model.py`, by the
connection of LinearRegression and Ridge, so every family that touched a
saved model or a host class imported the linear family's public module and
loaded its bindings.

Here the connection is made with no estimator class and no estimator binding
(`_native_classical_bridge.connect_neutral`). `linear_model` imports the pair
from this module and enters its two classes at its own import
(`_native_classical_bridge.connect_public_classes`), so
`linear_model._native_classical` and `linear_model._CLASSICAL` are these same
objects, at the same point of that module's import as before.

This module holds no arithmetic and imports no family.
"""
from . import _native_classical_bridge

_native_classical, _CLASSICAL = _native_classical_bridge.connect_neutral()

#: The lists of contexts copied from `_CLASSICAL` (`_host_common._ARCHIVE_COPIES`,
#: registered by reference, so a context added to it later is covered). A key
#: the linear classes' connection stores after a copy was taken is stored in
#: the copies too (`publish`), as it was when the copy was taken after it.
_COPY_LISTS = []


def register_copies(copies):
    """Record a list of contexts copied from `_CLASSICAL`. Once, by the
    module that made the copies, at its import."""
    _COPY_LISTS.append(copies)


def publish(keys):
    """Store `keys` in `_CLASSICAL` and in every context copied from it. Once
    per connection (`linear_model`'s import); never on a call."""
    _CLASSICAL.update(keys)
    for copies in _COPY_LISTS:  # glue: the registered copy lists, once at import
        for copy in copies:  # glue: the fixed saved-model contexts
            if copy is not _CLASSICAL:
                copy.update(keys)
