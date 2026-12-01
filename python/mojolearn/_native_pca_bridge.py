# SPDX-License-Identifier: Apache-2.0
"""Import-time connection for the native PCA owner."""


def connect(pca_class):
    # glue: connect native metadata and ABI entries once, before any operation
    from types import BuiltinFunctionType, GetSetDescriptorType, ModuleType
    import array
    import mmap
    import sys
    from collections import OrderedDict
    from . import _backend
    from ._native_classical_bridge import connect_shared as connect_classical, _numpy_free_context
    from ._native_host_owner import _binding
    from ._native_classical_warnings import connect_warnings

    # The PCA owner reads and returns ndarrays: it connects NumPy natively
    # when the caller has loaded it and refuses a fit or transform by name
    # otherwise (bindings/pca_native_door.mojo), so connecting never imports it.
    # The class-free classical connection (lane host-glue-finish-1): it was
    # `connect(Ridge, LinearRegression)`, which imported `linear_model` for
    # class keys no decomposition owner reads. It is table-free too (lane
    # post090-vsplit-C): the linear estimators' tables it filled loaded the
    # linear family's images here, and no decomposition owner reads them.
    _, shared = connect_classical()
    context = dict(shared)
    descriptor = next((vars(base)["__dict__"] for base in pca_class.__mro__  # glue: connect the native instance dictionary descriptor
                       if "__dict__" in vars(base)), None)
    if type(pca_class) is not type or type(descriptor) is not GetSetDescriptorType:
        raise TypeError("PCA owner requires a standard native instance dictionary")
    connected = {}
    selected = _backend.default_mode()
    for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: fixed numeric-mode ABI connection
        try:
            binding = _backend.binding("_mojolearn_decomp", mode)  # lane binding-split-2: PCA's own binding
            factory = binding.pca_native_api_v1
            if not isinstance(factory, BuiltinFunctionType):
                raise TypeError("PCA owner requires compiled pca_native_api_v1")
            connected[mode] = factory
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
            connected[mode] = type(error).__name__ + ": " + str(error)
    # A densified SciPy sparse X is written as an Array (host_sparse_native).
    context["output_context"] = _numpy_free_context()
    context.update(pca_class=pca_class, pca_dictionary_descriptor=descriptor, pca_bindings=connected,
                   pca_parameters=("copy", "device", "iterated_power", "n_components", "n_oversamples",
                                   "numeric_mode", "power_iteration_normalizer", "random_state",
                                   "svd_solver", "tol", "whiten"),
                   pca_state=("components_", "mean_", "singular_values_", "explained_variance_",
                              "explained_variance_ratio_", "noise_variance_", "n_components_",
                              "n_features_in_", "n_samples_", "input_copied_",
                              "_mojolearn_fitted", "_mojolearn_fitting"))
    # glue: fixed native scalar parser/warning context; this connects no
    # optimizer/training owner or numerical entry and imports no NumPy.
    scalar_context = dict(context)
    scalar_context.update(
        modules=sys.modules, module_type=ModuleType, input_context=context,
        container_types=(list, tuple, dict, set, frozenset, memoryview),
        scalar_types=(type(None), bool, int, float, complex, str, bytes),
        buffer_types=(bytes, bytearray, array.array, mmap.mmap),
        mapping_types=(dict, OrderedDict),
        numpy_names=("ndarray", "bool_", "int8", "uint8", "int16", "uint16", "int32", "uint32",
                     "int64", "uint64", "longlong", "ulonglong", "float16", "float32", "float64", "longdouble"),
        training_scalar_warnings=connect_warnings(),
        training_scalar_locations={name: (getattr(pca_class, name).__code__.co_filename,
                                          getattr(pca_class, name).__code__.co_firstlineno,
                                          pca_class.__module__)
                                   for name in ("fit", "fit_transform", "transform", "inverse_transform")})  # glue: fixed public scalar warning locations
    context["pca_fit_scalar_context"] = scalar_context
    # glue: resident folds retain the base image's descriptor, beside the
    # device store it owns. A CPU install keeps the existing host gather.
    from ._buffer import _native
    try:
        fold = _native("pca_fold_native_api_v1")
    except (ImportError, AttributeError, TypeError, RuntimeError):
        fold = None
    context["pca_fold_factory"] = fold if isinstance(fold, BuiltinFunctionType) else None
    # glue (lane vdf-tail-a): the base image of every mode imported now (its fold table published at init)
    from ._native_decomp_device_bridge import connect_fold_bases
    connect_fold_bases(context, "pca_fold_native_api_v1")
    # glue (lane vdf-scope-neural6): the GPU x_decomp image's device pool as a scope transport
    # (`x_decomp_store_v1`), per mode: a randomized PCA member takes a fold's rows there. A host-only
    # build exports none and the member keeps host rows.
    store = {}
    # glue (lane sc-sparse-pca-1): the same image's TruncatedSVD ABI factory, per mode, for the sparse (CSR)
    # fit and transform (bindings/pca_csr_fit_door.mojo); an image without it keeps the refusal text and a
    # CSR X is densified as before.
    csr = {}
    for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: fixed native provider images
        try:
            image = _backend.binding("_mojolearn_x_decomp", mode)
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
            image = None
        # The two names are read apart (vfix-host, verify smoke 681314a2cc): the CPU-only install's host
        # image exports no `x_decomp_store_v1` (NoCpuEntry), and reading both in one `try` dropped its CSR
        # factory too, so a CSR X was densified there (test_decomp_csr_boundary).
        try:
            factory = getattr(image, "x_decomp_store_v1") if image is not None else None
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
            factory = None
        store[mode] = factory if isinstance(factory, BuiltinFunctionType) else None
        try:
            csr_factory = getattr(image, "tsvd_decomp_native_api_v1", None) if image is not None else None
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
            csr_factory = None
        csr[mode] = (csr_factory if isinstance(csr_factory, BuiltinFunctionType)
                     else "ImportError: the decomposition image exports no tsvd_decomp_native_api_v1")
    context["pca_decomp_store"] = store
    context["pca_csr_decomp"] = csr
    # glue: the CPU image of `device="cpu"`, registered now and loaded at the first device="cpu" admission (fx-host-import)
    from ._native_decomp_device_bridge import connect_cpu_device, DECOMP_HOST, X_DECOMP_HOST
    connect_cpu_device(context, DECOMP_HOST, {"pca_native_api_v1": "pca_cpu_bindings"})
    connect_cpu_device(context, X_DECOMP_HOST, {"tsvd_decomp_native_api_v1": "pca_csr_cpu_decomp"})  # lane sc-sparse-pca-1
    from ._host_import_aliases import connect_owners  # the decomposition owner, at its family's import (lane host-owner-load-1)
    connect_owners("_mojolearn_runtime_decomp_host")
    entry = _binding()._module.pca_native_call
    if not isinstance(entry, BuiltinFunctionType):
        raise TypeError("PCA owner requires a compiled pca_native_call")
    return entry, context


def connect_public(pca_class):
    """Connect the compiled owner of the public PCA class once, at import;
    returns its entry and context. An install without the compiled owner
    keeps the package importable and PCA explains what is missing."""
    try:
        return connect(pca_class)
    except ImportError as error:
        message = f"mojolearn: PCA is unavailable: {error}"

        def unavailable(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
        return unavailable, {"pca_unavailable": message}
