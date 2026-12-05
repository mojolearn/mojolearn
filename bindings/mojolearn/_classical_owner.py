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
# The one function this module runs is imported by name (lane select-jump-1, 2026-11-28): the same import of
# `_native_classical_bridge`, at the same point, and the same one call. Imported as a module object, the bridge
# (which reads `sys.modules` and `vars(...)`) is entered WHOLE by tools/lane_select.py (`_module_region_members`
# refuses to narrow such a module), and its whole region holds the linear estimators' and TSQR loads
# (`_connect_tables`, `connect_host`), which `connect_neutral` never runs: every lane that reached this module only
# for `_CLASSICAL` (`_feature_names._connect`, `_host_common`, `_forest_host`) was charged the linear and decomp
# families.
from ._native_classical_bridge import connect_neutral

_native_classical, _CLASSICAL = connect_neutral()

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
