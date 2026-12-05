# SPDX-License-Identifier: Apache-2.0
"""Import-time connection of MinMaxScaler's compiled owner and fixed ABI."""


def _entries(prep, xprep):
    # glue: the compiled preprocessing and x_prep exports of one pair of images, connected during import
    from types import BuiltinFunctionType
    entries = {}
    for name in ("minmax_fit", "minmax_fit_direct", "minmax_transform", "minmax_transform_direct", "minmax_fit_transform", "preprocessing_numeric_mode"):  # glue: compiled preprocessing exports
        try:
            entry = getattr(prep, name)
        except (AttributeError, ImportError):
            if name in ("minmax_fit_direct", "minmax_transform_direct", "minmax_fit_transform"):
                continue
            raise
        if not isinstance(entry, BuiltinFunctionType):
            raise TypeError(f"MinMaxScaler requires compiled {name}")
        entries[name] = entry
    for name in ("x_prep_run", "x_prep_numeric_mode", "x_prep_vendor"):  # glue: native missing-value and running-extrema executor
        entry = getattr(xprep, name)
        if not isinstance(entry, BuiltinFunctionType):
            raise TypeError(f"MinMaxScaler requires compiled {name}")
        entries[name] = entry
    return entries


def connect(scaler_class):
    # glue: retain compiled ABI entries and metadata during package setup
    from types import BuiltinFunctionType, MethodType
    import sys
    from . import _backend
    from ._native_classical_bridge import _numpy_free_context, _state_context, _layout
    from ._native_host_owner import _binding

    context = _state_context()
    context["output_context"] = _numpy_free_context()
    connected = {}
    for mode in ("identical", "fast"):  # glue: fixed numeric-mode ABI setup
        try:
            connected[mode] = _entries(_backend.binding("_mojolearn_preprocessing", mode),
                                       _backend.binding("_mojolearn_x_prep", mode))
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
            connected[mode] = type(error).__name__ + ": " + str(error)
    from ._host_import_aliases import connect_owners  # the prep owner, at its family's import (lane host-owner-load-1)
    connect_owners("_mojolearn_runtime_prep_host")
    module = _binding()._module
    call = module.minmax_scaler_native_call
    attribute = module.standard_scaler_attribute_call
    if not isinstance(call, BuiltinFunctionType) or not isinstance(attribute, BuiltinFunctionType):
        raise TypeError("MinMaxScaler requires compiled native lifecycle and attribute entries")
    context.update(scaler_bindings=connected, scaler_class=scaler_class, scaler_host_contexts={},
                   classical_getframe=sys._getframe)
    descriptor = module.classical_attribute_descriptor(MethodType(attribute, context))
    scaler_class.__getattribute__ = descriptor
    context.update(classical_attribute_descriptor=descriptor, classical_public_layouts={},
                   classical_public_installed=True)
    context["classical_public_layouts"][scaler_class] = _layout(scaler_class, descriptor)
    # The CPU context of `device="cpu"`: the host preprocessing and x_prep images beside the device ones.
    from ._native_prep_device import connect_cpu_device
    connect_cpu_device(context, lambda load: _entries(load("_mojolearn_preprocessing_host"),
                                                      load("_mojolearn_x_prep_host")))
    return call, context


def connect_host(cls, context, prep, xprep, training):
    # glue: only _classical_host supplies the explicit CPU API's fixed entries
    from types import BuiltinFunctionType
    host = dict(context)
    entries = {"minmax_transform": prep.minmax_transform,
               # lane binding-split-2: `prep` is the preprocessing host binding (was the estimators host's copy)
               "preprocessing_numeric_mode": prep.preprocessing_numeric_mode,
               "x_prep_run": xprep.x_prep_run,
               "x_prep_numeric_mode": xprep.x_prep_numeric_mode,
               "x_prep_vendor": xprep.x_prep_vendor}
    if any(not isinstance(entry, BuiltinFunctionType) for entry in entries.values()):  # glue: host ABI identity
        raise TypeError("HostMinMaxScaler requires compiled CPU entries")
    if isinstance(training, str):
        entries["scaler_training_error"] = training
    else:
        try:
            entry = training.minmax_fit
            if not isinstance(entry, BuiltinFunctionType):
                raise TypeError("HostMinMaxScaler requires compiled minmax_fit")
            if training.preprocessing_numeric_mode() != 1 or training.preprocessing_vendor() != "cpu":
                raise ValueError("HostMinMaxScaler training requires the CPU identical binding")
            entries["minmax_fit"] = entry
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
            entries["scaler_training_error"] = type(error).__name__ + ": " + str(error)

    host.update(scaler_explicit_host=True, scaler_bindings={"identical": entries})
    context["scaler_host_contexts"][cls] = host
