# SPDX-License-Identifier: Apache-2.0
"""Exact SVR provider connection. Lane typed-core-L2 wave 5b: the SVR door's
per-model resident lease (`SvrResidentPin`, `SvrPreparedLease`,
`svr_resident_pin`) deleted with that door (recoverable at the commit's
parent): the KernelSvm member holds one lease per fitted state
(svm/kernel_svm_member.mojo `_lease`)."""
from std.python import PythonObject
from core.svr_native_api import SVR_NATIVE_ABI, SVR_NATIVE_COUNT, SvrNativeDriver
from providers.python.neural_descriptor_pyapi_door import NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once


@fieldwise_init
struct SvrConnection(Movable):
    var provider: PythonObject
    var driver: SvrNativeDriver


def svr_connection(binding: PythonObject) raises -> SvrConnection:
    var factory = neural_descriptor_entry(binding, "svr_native_api_v1")
    var provider = neural_descriptor_connect_factory_once(factory, String(SVR_NATIVE_ABI), SVR_NATIVE_COUNT)
    return SvrConnection(provider, SvrNativeDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry))
