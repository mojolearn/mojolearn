# SPDX-License-Identifier: Apache-2.0
"""Import-time connection for the native IncrementalPCA owner."""


def connect(ipca_class):
    # glue: connect the compiled decomp drivers once, before any operation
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
    decomp = {}
    selected = _backend.default_mode()
    for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: fixed numeric-mode ABI connection
        try:
            binding = _backend.binding("_mojolearn_x_decomp", mode)
            factory = getattr(binding, "ipca_native_api_v1", None)
            if factory is not None and not isinstance(factory, BuiltinFunctionType):
                raise TypeError("IncrementalPCA requires a compiled native descriptor factory")
            decomp[mode] = factory
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
            decomp[mode] = type(error).__name__ + ": " + str(error)
    # Fitted arrays and projections are mojolearn Arrays, as `_M.out` made them.
    context["output_context"] = _numpy_free_context()
    context.update(ipca_class=ipca_class, ipca_bindings=decomp)
    # glue: the CPU image of `device="cpu"`, registered now and loaded at the first device="cpu" admission (fx-host-import)
    from ._native_decomp_device_bridge import connect_cpu_device, X_DECOMP_HOST
    connect_cpu_device(context, X_DECOMP_HOST, {"ipca_native_api_v1": "ipca_cpu_bindings"})
    from ._host_import_aliases import connect_owners  # the decomposition owner, at its family's import (lane host-owner-load-1)
    connect_owners("_mojolearn_runtime_decomp_host")
    entry = _binding()._module.ipca_native_call
    if not isinstance(entry, BuiltinFunctionType):
        raise TypeError("IncrementalPCA owner requires a compiled ipca_native_call")
    return entry, context


def connect_public(ipca_class):
    """Connect the compiled owner of the public IncrementalPCA class once, at
    import; returns its entry and context. An install without the compiled
    owner keeps the package importable and IncrementalPCA explains what is
    missing."""
    try:
        return connect(ipca_class)
    except (ImportError, AttributeError) as error:
        message = f"mojolearn: IncrementalPCA is unavailable: {error}"

        def unavailable(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
        return unavailable, {"ipca_unavailable": message}
