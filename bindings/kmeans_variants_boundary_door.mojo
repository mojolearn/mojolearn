# SPDX-License-Identifier: Apache-2.0
"""Native variant connection and unpack/pack owners; no numerical algorithms."""
from std.python import PythonObject
from bindings.admitted_family_door import admit_family
from bindings.classical_arrays_door import classical_address
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from core.kmeans_variants_api import (
    KMEANS_VARIANTS_ABI, KMEANS_VARIANTS_COUNT, VARIANTS_MODE, VARIANTS_CAPABILITIES,
    KMeansVariantsDriver, VariantsSpan,
)
from core.kmeans_variants_plan import VariantsAuxiliary


@fieldwise_init
struct KMeansVariantsConnection(Movable):
    var provider: PythonObject
    var driver: KMeansVariantsDriver
    var capabilities: Int


def variants_connection(binding: PythonObject) raises -> KMeansVariantsConnection:
    var factory = neural_descriptor_entry(binding, "kmeans_variants_native_api_v1")
    var provider = neural_descriptor_connect_factory_once(factory, String(KMEANS_VARIANTS_ABI), KMEANS_VARIANTS_COUNT)
    var driver = KMeansVariantsDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    var mode = driver.metadata(VARIANTS_MODE)
    if mode != 0 and mode != 1:
        raise Error("KMeans variants native provider: unsupported compiled numeric mode")
    var capabilities = driver.metadata(VARIANTS_CAPABILITIES)
    return KMeansVariantsConnection(provider, driver^, capabilities)


def variants_span(value: PythonObject) raises -> VariantsSpan:
    if value is None:
        return VariantsSpan(0, 0)
    var count = Int(py=value.size)
    return VariantsSpan(Int(py=classical_address(value)) if count else 0, count)



struct VariantsAuxiliaryPins(Movable):
    # Boundary-only keepalive for admitted/repacked input buffers. RUN uses
    # the native span plan and never indexes these Python values.
    var owners: List[PythonObject]
    var plan: VariantsAuxiliary

    def __init__(out self, parts: List[PythonObject], context: PythonObject) raises:
        self.owners = List[PythonObject]()
        var total = 0
        for part in parts:  # admission: at most three ordered Python inputs
            if part is not None:
                var owner = admit_family(part, -1, "aux", context).array
                var count = Int(py=owner.size)
                if count < 0 or total > 9223372036854775807 - count:
                    raise Error("ValueError: cluster auxiliary size exceeds native storage")
                total += count
                self.owners.append(owner)
        if len(self.owners) == 1:
            # One part (MiniBatchKMeans' weights alone, or its starting
            # centers alone; a partial fit's first-call init array): the
            # entry reads the admitted array's own words, pinned in
            # `owners` through the call. The old code allocated `total`
            # floats and copied this one part into them on every fit /
            # partial_fit call (no loop above the call: once per public
            # operation, n words for the weights).
            self.plan = VariantsAuxiliary(borrowed=variants_span(self.owners[0]))
            _ = self.owners
            return
        # The old helper admitted every part, allocated the destination, then
        # read source addresses. Preserve that refusal/allocation sequence.
        self.plan = VariantsAuxiliary(total)
        var spans = List[VariantsSpan]()
        for owner in self.owners:  # admission: ordered source addresses
            spans.append(variants_span(owner))
        self.plan.copy_parts(spans)
        _ = self.owners


# TOMBSTONE: variants_pack_f32, variants_pack_i32 and VariantsPackedResult (the KMeans-variants doors' `array.array`
# result copies) deleted by lane typed-core-L4 wave 4f: every variants class publishes member views; recoverable at
# its parent commit.
