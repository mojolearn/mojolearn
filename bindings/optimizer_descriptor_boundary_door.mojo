# SPDX-License-Identifier: Apache-2.0
"""Optimizer descriptor UNPACK: exact factories and lifetime pins stay here."""
from std.python import PythonObject
from core.shared_slot import SharedSlot
from providers.python.neural_descriptor_pyapi_door import (
    _neural_descriptor_function_owner,
    NeuralDescriptorProvider, neural_descriptor_connect_once, neural_descriptor_connect_factory_once,
)
from training.optimizer_native_api import OPTIMIZER_NATIVE_ABI, OPT_NATIVE_COUNT, OptimizerNativeDriver
from training.optimizer_descriptor_boundary_run import (
    optimizer_connection_index, optimizer_connection_add, optimizer_record_driver, optimizer_record_mode,
    optimizer_record_device,
)
from bindings.py_provider_pins import ProviderPins, provider_word
from bindings.optimizer_keys_unpack import optimizer_keys
from bindings.py_balanced import py_item
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_execute
from core.native_descriptor_abi import PRIMITIVE_ABI_NAME

# The neural primitive table's operation count (training/native_primitive_dispatch.mojo; the count every
# connector of "neural_primitives_api_v1" passes) and the host layer operations the training doors call on it.
comptime TRAINING_PRIMITIVE_COUNT = 29
comptime PRIM_EMBEDDING_FORWARD = 0
comptime PRIM_EMBEDDING_BACKWARD = 1
comptime PRIM_RMS_NORM_FORWARD = 2
comptime PRIM_RMS_NORM_BACKWARD = 3
comptime PRIM_LINEAR_FORWARD = 4
comptime PRIM_LINEAR_BACKWARD = 5
comptime PRIM_CE_LOSS = 8


# GIL-owned boundary pins: providers pin extension images, capsule tables and
# factories; algorithm calls receive only the typed driver copy from the RUN
# record at the same index (training/optimizer_descriptor_boundary_run.mojo).
comptime OPTIMIZER_PROVIDER_PINS = SharedSlot[ProviderPins, "MojolearnOptimizerProviderPinsV1"]


def optimizer_provider(module: PythonObject) raises -> PythonObject:
    return neural_descriptor_connect_once(module, "optimizer_native_api_v1", String(OPTIMIZER_NATIVE_ABI), OPT_NATIVE_COUNT)


def optimizer_provider_entries(entries: PythonObject) raises -> PythonObject:
    var nk = optimizer_keys()
    var factory = py_item(entries, nk[].k_optimizer_native_api_v1)
    var provider = neural_descriptor_connect_factory_once(factory, String(OPTIMIZER_NATIVE_ABI), OPT_NATIVE_COUNT)
    # The provider's module is the compiled owner of the factory function
    # (PyCFunction self). The bridge's `entries["module"]` is the public
    # binding module, which since the merged-binding layout re-exports the
    # host unit's functions (`mojolearn._mojolearn_training` ->
    # `mojolearn._host._mojolearn_training_host`), so an identity test against
    # it refused every optimizer endpoint (verify 2026-11-12: 84 public API
    # failures, training-mlp-sessions). Accept the admitted module or the
    # factory's own compiled owner; anything else is a foreign descriptor.
    ref owner = provider.downcast_value_ptr[NeuralDescriptorProvider]()[].module
    if owner is not py_item(entries, nk[].k_module) and owner._obj_ptr != _neural_descriptor_function_owner(factory):
        raise Error("TypeError: optimizer descriptor must belong to its connected native extension")
    return provider


def _optimizer_connection(provider: PythonObject) raises -> Int:
    var index = optimizer_connection_index(provider_word(provider))
    if index >= 0:
        return index
    # One complete typed record is published by RUN (its metadata reads may
    # raise before anything is appended); the pin append that follows cannot
    # raise, so the record and pin lists keep the same length.
    index = optimizer_connection_add(provider_word(provider),
        provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    OPTIMIZER_PROVIDER_PINS.get_or_create_ptr()[].providers.append(provider)
    return index


def optimizer_driver(provider: PythonObject) raises -> OptimizerNativeDriver:
    return optimizer_record_driver(_optimizer_connection(provider))


def optimizer_native_mode(provider: PythonObject) raises -> Int:
    return optimizer_record_mode(_optimizer_connection(provider))


def optimizer_device_available(provider: PythonObject) raises -> Bool:
    return optimizer_record_device(_optimizer_connection(provider))


def training_primitive_call(entries: PythonObject, op: Int, addresses: List[Int], ints: List[Int],
                            floats: List[Float64]) raises -> Int:
    """One host layer operation `op` (PRIM_*) of the connected training image's typed primitive table, with the GIL
    released (lane typed-core-L8 wave 4e; was the by-name entry called with two Python lists, whose binding read the
    words back and released the GIL itself). `entries` is the bridge's admitted cells of one mode: the factory is
    read once (one dictionary read) and its provider connected once per process
    (`neural_descriptor_connect_factory_once`: a hit is one identity compare)."""
    var nk = optimizer_keys()
    var provider = neural_descriptor_connect_factory_once(
        py_item(entries, nk[].k_neural_primitives_api_v1), String(PRIMITIVE_ABI_NAME), TRAINING_PRIMITIVE_COUNT)
    return neural_descriptor_execute(provider, op, addresses, ints, floats)


def training_optimizer_call(entries: PythonObject, op: Int, addresses: List[Int], ints: List[Int],
                            floats: List[Float64]) raises -> Int:
    """One operation `op` (OPT_NATIVE_*) of the connected training image's optimizer native table with the GIL
    released (lane typed-core-L8 wave 4f: the device-array layer entries the doors read by name). `entries` is the
    bridge's admitted cells of one mode: the factory is one dictionary read, its provider connected once."""
    return neural_descriptor_execute(optimizer_provider_entries(entries), op, addresses, ints, floats)
