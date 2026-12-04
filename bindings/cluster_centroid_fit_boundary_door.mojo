# SPDX-License-Identifier: Apache-2.0
"""Connection to the MeanShift/AffinityPropagation (centroid-fit) entries."""
from std.python import PythonObject
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from core.cluster_centroid_fit_api import (
    CENTROID_FIT_ABI, CENTROID_FIT_COUNT, CentroidFitDriver,
)


@fieldwise_init
struct CentroidFitConnection(Movable):
    var provider: PythonObject
    var driver: CentroidFitDriver


def centroid_fit_connection(binding: PythonObject) raises -> CentroidFitConnection:
    var factory = neural_descriptor_entry(binding, "cluster_centroid_fit_native_api_v1")
    var provider = neural_descriptor_connect_factory_once(factory, String(CENTROID_FIT_ABI), CENTROID_FIT_COUNT)
    var driver = CentroidFitDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("cluster centroid native provider: unsupported compiled numeric mode")
    return CentroidFitConnection(provider, driver^)


# TOMBSTONE: CentroidPackedResult (the MeanShift/AffinityPropagation door's array.array result copies) deleted by lane
# typed-core-L4 wave 4e: both classes publish views of their x_cluster member state; recoverable at its parent commit.
