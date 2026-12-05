# SPDX-License-Identifier: Apache-2.0
"""Spectral UNPACK/PACK pins around one native request per numerical operation."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from core.spectral_native_api import (
    SPECTRAL_NATIVE_ABI, SPECTRAL_NATIVE_COUNT, SPECTRAL_CAPABILITIES, SpectralDriver, SpectralEmbeddingRequest,
)
from bindings.spectral_umap_routes_unpack import spectral_umap_entry
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_connect_factory_once,
)

# TOMBSTONE: `SpectralPredictionPins`, `SpectralStatePins`, `spectral_fit_run`, `spectral_query_run` deleted by lane
# typed-core-L4 wave 5: their one caller, SpectralClustering's old fit / predict door, is an adapter over the
# Spectral member now (providers/python/member_spectral_boundary_door.mojo). Recoverable at d8227f9461.


@fieldwise_init
struct SpectralRoutePins(Movable):
    var metrics: PythonObject
    var decomp: PythonObject
    var base: PythonObject
    var cluster: PythonObject


struct SpectralConnection(Movable):
    var provider: PythonObject
    var driver: SpectralDriver
    var capabilities: Int

    def __init__(out self, binding: PythonObject, context: PythonObject) raises:
        # Captured namespaces retain exact compiled entries; the connection
        # resolves and pins the factory's actual extension image, not the copy.
        var factory = spectral_umap_entry(binding, "spectral_native_api_v1", context)
        var provider = neural_descriptor_connect_factory_once(factory,
            String(SPECTRAL_NATIVE_ABI), SPECTRAL_NATIVE_COUNT)
        self.driver = SpectralDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
        self.capabilities = self.driver.metadata(SPECTRAL_CAPABILITIES)
        self.provider = provider


def spectral_embedding_run(connection: SpectralConnection, request: SpectralEmbeddingRequest) raises -> Int:
    var columns: Int
    try:
        with GILReleased(Python()):
            columns = connection.driver.embed(request)
    finally:
        _ = connection.provider
    return columns
