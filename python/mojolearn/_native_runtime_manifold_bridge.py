# SPDX-License-Identifier: Apache-2.0
"""Import-time connection of the compiled manifold orchestration owner."""
from types import FunctionType

_ENTRY = None

_LIFECYCLE_METHODS = {
    # the defining module of each method (lane py-algo-b3 moved these classes out of `_expansion_decomp`)
    ("mojolearn._decomp_manifold", "Isomap"): ("fit", "fit_transform", "transform"),
    ("mojolearn._decomp_manifold", "ClassicalMDS"): ("fit", "fit_transform"),
    ("mojolearn._decomp_manifold", "MDS"): ("fit", "fit_transform"),
    ("mojolearn._decomp_manifold", "LocallyLinearEmbedding"): ("fit", "fit_transform", "transform"),
    ("mojolearn._manifold_tsne", "TSNE"): ("fit", "fit_transform"),
}


def native_lifecycle(method):
    """Declare an original native method before _mode sees its class."""
    if type(method) is not FunctionType:
        raise TypeError("manifold lifecycle requires the package's original public method")
    owner, separator, name = method.__qualname__.rpartition(".")
    names = _LIFECYCLE_METHODS.get((method.__module__, owner), ())
    if not separator or name not in names:
        raise TypeError("manifold lifecycle requires the package's original public method")
    # These flags already described the finished native methods. Publish them
    # before class creation, avoiding output/fit/CPU wrappers and later unwraps.
    # Constructors keep their independent numeric_mode injection unchanged.
    method._mojolearn_native_public_operation = True
    method._mojolearn_public_out = True
    method._mojolearn_validates = True
    if name in ("fit", "fit_transform"):
        method._mojolearn_tracks_fit = True
    else:
        method._mojolearn_needs_fit = True
    return method


#: The binding routes each caller's estimators read (`estimator_binding_routed`):
#: Isomap, MDS, ClassicalMDS and LocallyLinearEmbedding `_mojolearn_x_decomp`
#: (bindings/mani_decomp_native_door.mojo); TSNE `_mojolearn_x_ann` and
#: `_mojolearn_estimators` (bindings/mani_tsne_native_unpack.mojo:117-118); UMAP
#: `_mojolearn_x_decomp` and `_mojolearn_metrics` (bindings/mani_umap_native_door.mojo).
#: A caller names its own (lane py-tables-1); a caller that names none still
#: connects all four, as every caller did before.
_ALL_ROUTES = ("_mojolearn_x_decomp", "_mojolearn_x_ann", "_mojolearn_estimators", "_mojolearn_metrics")
_CONNECTED = set()


def connect(*bindings):
    """Return the retained native entry and shared family context, after
    connecting the binding routes `bindings` (each once per process; none
    named: `_ALL_ROUTES`)."""
    global _ENTRY
    from . import _backend, _native_family_bridge
    from types import BuiltinFunctionType

    names = tuple(name for name in (bindings or _ALL_ROUTES) if name not in _CONNECTED)  # glue: the caller's fixed binding names, at its import
    if names:
        _native_family_bridge.connect_bindings(*names)
        _CONNECTED.update(names)
    if _ENTRY is None:
        try:
            # Replaces the same orchestration inside tokenizer._binding().
            # Numerical bindings and their resident stores keep their owners.
            module = _backend.load_host_module("_mojolearn_runtime_manifold_host")  # import-time: import-time connection of existing native manifold orchestration
            entry = module.manifold_native_call
            if not isinstance(entry, BuiltinFunctionType):
                raise TypeError("manifold requires the compiled manifold_native_call entry")
            _ENTRY = entry
        except ImportError as error:
            # Missing-owner refusal only; never execute through another owner.
            _ENTRY = _native_family_bridge._unavailable(error)
    context = _native_family_bridge.shared_context()
    context["family_mani_door"] = _ENTRY
    return _ENTRY, context
