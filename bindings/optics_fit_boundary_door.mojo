# SPDX-License-Identifier: Apache-2.0
"""OPTICS provider admission; no numerical decisions. (Its output exporters,
`OpticsPackedResult`, were deleted by lane typed-core-L4 wave 3: the public
OPTICS.fit packs from its member, providers/python/member_xcluster_boundary_door.mojo.)"""
from std.python import PythonObject
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from core.optics_fit_api import OPTICS_FIT_ABI, OPTICS_FIT_COUNT, OpticsFitDriver


@fieldwise_init
struct OpticsFitConnection(Movable):
    var provider: PythonObject
    var driver: OpticsFitDriver


def optics_fit_connection(binding: PythonObject) raises -> OpticsFitConnection:
    var factory = neural_descriptor_entry(binding, "optics_fit_native_api_v1")
    var provider = neural_descriptor_connect_factory_once(factory, String(OPTICS_FIT_ABI), OPTICS_FIT_COUNT)
    var driver = OpticsFitDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("OPTICS native provider: unsupported compiled numeric mode")
    return OpticsFitConnection(provider, driver^)
