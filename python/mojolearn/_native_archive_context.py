# SPDX-License-Identifier: Apache-2.0
"""Import-time connection of the saved-model owner's CONTEXT: the compiled
classical entry and the save / archive contexts every public estimator's
`save`, `digest_`, `training_digest_`, reset-params and attribute plans read.

`digest_` and `save` are classical operations (`fitted_digest`,
`archive_save`: bindings/classical_native_pack.mojo, run by the classical
owner itself); only `load(path)` (`host_archive_load`) and the composition
estimators go through the composition door. So `import mojolearn` and every
estimator family connect this context here, and the composition door is
connected by `_native_archive_bridge.connect()`, which the modules that load
a saved model or register an archived class call at their import (lane
hub-reach-2, 2026-11-28). `_native_archive_bridge` holds the same two
objects once it connects.
"""

_ENTRY = None
_CONTEXT = None

# Optional NumPy ABI metadata a load must never publish: loads return
# mojolearn Arrays on every install, as `_serialize.read_npz` did.
_NUMPY_KEYS = ("ndarray", "scalar_type", "integer", "numeric_dtypes",
               "class_dtypes", "float_types", "float32", "float64", "int64")


def _unavailable(error):
    # glue: an install without the compiled owner keeps the package
    # importable; save and load then explain what is missing.
    message = f"mojolearn: saving and loading models needs the compiled host binding: {error}"

    def unavailable(*args):
        raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    return unavailable


def connect():
    """`(entry, context)`: the compiled saved-model owner and the context
    every connected class shares. Connected once; later calls return the
    same pair. Connects no door."""
    global _ENTRY, _CONTEXT
    if _CONTEXT is not None:
        return _ENTRY, _CONTEXT
    from types import BuiltinFunctionType, GetSetDescriptorType
    from . import _backend
    from ._native_classical_bridge import _state_context
    from ._labels import ClassLabels
    try:
        from ._native_host_owner import _binding
        entry = _binding()._module.classical_native_call
        if not isinstance(entry, BuiltinFunctionType):
            raise TypeError("model archives require the compiled classical_native_call entry")
        save = _state_context()
        archive = _state_context()
    except ImportError as error:
        _ENTRY, _CONTEXT = _unavailable(error), {"archive_unavailable": str(error)}
        return _ENTRY, _CONTEXT
    _backend.default_mode()  # glue: settle the process default the saved mode falls back to
    for key in _NUMPY_KEYS:  # glue: remove optional NumPy ABI metadata once at connection
        archive.pop(key, None)
    archive.update(host_archive_dict_descriptor_type=GetSetDescriptorType,
                   host_archive_formats={}, host_archive_fitted_estimators=[],
                   host_archive_classical_formats=(), host_archive_forest_formats=(),
                   host_archive_lifetime_layouts={}, archive_class_formats={})
    from ._native_table_key import KEYS as _native_table_keys
    # A loader that takes `device` (HDBSCAN.load) admits it with the
    # constructor's check (bindings/classical_trees_door.mojo): the class
    # table, the backend's fields and the lazy CPU-image connection.
    from ._device_table import connect_context as _device_connect_context
    _device_connect_context(save)
    save.update(archive_save_schemas={}, archive_save_writers={}, host_archive_context=archive,
                native_table_keys=_native_table_keys,
                classifier_labels_class=ClassLabels,
                classifier_labels_namespace=dict(vars(ClassLabels)),
                classifier_labels_mro=type.__dict__["__mro__"].__get__(ClassLabels))
    _ENTRY, _CONTEXT = entry, save
    return _ENTRY, _CONTEXT
