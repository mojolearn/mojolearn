# SPDX-License-Identifier: Apache-2.0
# PACK of OneClassSVM's queries: the public result vector of score_samples,
# decision_function and predict (providers/python/xneighbors_public_door.mojo
# section "OneClassSVM", the adapter over the XNEIGHBORS member).
#
# TOMBSTONE: `OcFitOutputs`, `oc_fit_outputs`, `oc_fit_pack` (the deleted door's fit PACK, last caller
# bindings/svc_ocsvm_native_door.mojo, deleted by 4c7a07f5dd) deleted by lane typed-core-L4 wave 5: the fit
# publishes views of the member state (`_oc_pack_views`, same fields, same order). Recoverable at d8227f9461.
from std.python import Python, PythonObject
from bindings.classical_arrays_door import classical_address
from bindings.family_common_pack import family_array


@fieldwise_init
struct OcPublicVector(Movable):
    """A query's public result vector and its address for RUN."""
    var value: PythonObject
    var address: Int


def oc_public_vector(count: Int, typestr: String, context: PythonObject) raises -> OcPublicVector:
    """`count` zeroed items of `typestr` ("<f4" scores, "<i8" labels)."""
    var value = family_array(Python.tuple(PythonObject(count)), typestr, context)
    return OcPublicVector(value, Int(py=classical_address(value)))
