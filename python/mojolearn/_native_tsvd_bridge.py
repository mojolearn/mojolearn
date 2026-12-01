# SPDX-License-Identifier: Apache-2.0
"""Import-time connection for the native TruncatedSVD owner."""


def connect(tsvd_class):
    # glue: connect the compiled estimators and decomp entries once, before any operation
    from types import BuiltinFunctionType
    from . import _backend
    from ._native_classical_bridge import connect_shared as connect_classical, _numpy_free_context
    from ._native_host_owner import _binding

    # The class-free classical connection (lane host-glue-finish-1): it was
    # `connect(Ridge, LinearRegression)`, which imported `linear_model` for
    # class keys no decomposition owner reads. It is table-free too (lane
    # post090-vsplit-C): the linear estimators' tables it filled loaded the
    # linear family's images here, and no decomposition owner reads them.
    _, shared = connect_classical()
    context = dict(shared)
    connected = {}
    decomp = {}
    selected = _backend.default_mode()
    for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: fixed native provider images
        for basename, name, table in (("_mojolearn_decomp", "tsvd_native_api_v1", connected),  # lane binding-split-2
                                      ("_mojolearn_x_decomp", "tsvd_decomp_native_api_v1", decomp)):  # glue: fixed descriptor factories
            try:
                factory = getattr(_backend.binding(basename, mode), name)
                if not isinstance(factory, BuiltinFunctionType):
                    raise TypeError(f"TruncatedSVD owner requires compiled {name}")
                table[mode] = factory
            except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
                table[mode] = type(error).__name__ + ": " + str(error)
    # Fitted arrays are mojolearn Arrays, as `_buffer.empty` made them.
    context["output_context"] = _numpy_free_context()
    # glue (lane a8d): the Gram fit of a cross-validation fold resident on
    # the device, exported by the identical GPU base binding next to the
    # fold store it reads (bindings/msel_device_unpack.mojo); a build without it
    # (the CPU column) leaves None and the door gathers host rows.
    from ._buffer import _native
    try:
        fold = _native('tsvd_fold_native_api_v1')
    except (ImportError, AttributeError, TypeError, RuntimeError):
        fold = None
    context["tsvd_fold_factory"] = fold if isinstance(fold, BuiltinFunctionType) else None
    # glue (lane vdf-tail-a): the base image of every mode imported now (its fold table published at init)
    from ._native_decomp_device_bridge import connect_fold_bases
    connect_fold_bases(context, "tsvd_fold_native_api_v1")
    # glue (lane vdf-scope-neural5): the GPU x_decomp image's device pool as a scope transport
    # (`x_decomp_store_v1`), per mode: a randomized TruncatedSVD member takes a fold's rows there. A host-only
    # build exports none and the member keeps host rows.
    store = {}
    for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: fixed native provider images
        try:
            factory = getattr(_backend.binding("_mojolearn_x_decomp", mode), "x_decomp_store_v1")
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
            factory = None
        store[mode] = factory if isinstance(factory, BuiltinFunctionType) else None
    context["tsvd_decomp_store"] = store
    context.update(tsvd_class=tsvd_class, tsvd_bindings=connected, tsvd_decomp=decomp,
                   tsvd_host_factory="ImportError: Mojolearn host TruncatedSVD provider is unavailable")
    # glue: the CPU images of `device="cpu"`, registered now and loaded at the first device="cpu" admission (fx-host-import)
    from ._native_decomp_device_bridge import connect_cpu_device, DECOMP_HOST, X_DECOMP_HOST
    connect_cpu_device(context, DECOMP_HOST, {"tsvd_native_api_v1": "tsvd_cpu_bindings"})
    connect_cpu_device(context, X_DECOMP_HOST, {"tsvd_decomp_native_api_v1": "tsvd_cpu_decomp"})
    from ._host_import_aliases import connect_owners  # the decomposition owner, at its family's import (lane host-owner-load-1)
    connect_owners("_mojolearn_runtime_decomp_host")
    entry = _binding()._module.tsvd_native_call
    if not isinstance(entry, BuiltinFunctionType):
        raise TypeError("TruncatedSVD owner requires a compiled tsvd_native_call")
    return entry, context


def connect_public(tsvd_class):
    """Connect the compiled owner of the public TruncatedSVD class once, at
    import; returns its entry and context. An install without the compiled
    owner keeps the package importable and TruncatedSVD explains what is
    missing."""
    try:
        return connect(tsvd_class)
    except (ImportError, AttributeError) as error:
        message = f"mojolearn: TruncatedSVD is unavailable: {error}"

        def unavailable(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
        return unavailable, {"tsvd_unavailable": message}
