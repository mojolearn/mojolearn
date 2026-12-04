# SPDX-License-Identifier: Apache-2.0
# Public neighbor-family dispatch. PolynomialCountSketch UNPACK/PACK passes
# typed options, dimensions and requests to core.pcs_native_api; native PCS
# draw/sketch/FFT kernels and the existing route defaults remain unchanged.
from std.os import getenv
from std.python import PythonObject
from bindings.py_balanced import py_type, py_setitem
from bindings.classical_arrays_door import classical_address
from bindings.classical_validate_unpack import classical_view
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin, array_shape_once, array_metadata_once
from core.cast_in import CAST_KIND_SIGNED
from core.pcs_native_api import PCSFitPlan, pcs_options, pcs_feature_width
from bindings.pcs_native_boundary_pack import pcs_binding, pcs_array
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.family_common_pack import family_field


def _pcs_int(value: PythonObject, name: String) raises -> Int:
    if py_type(value) is not py_type(PythonObject(0)):
        raise Error("TypeError: PolynomialCountSketch " + name + " must be a native int")
    return Int(py=value)


def _pcs_real(value: PythonObject, name: String) raises -> Float64:
    var cls = py_type(value)
    if cls is not py_type(PythonObject(0)) and cls is not py_type(PythonObject(0.0)):
        raise Error("TypeError: PolynomialCountSketch " + name + " must be a native real number")
    return Float64(py=value)


def _pcs_hash(source: PythonObject, degree: Int, name: String, context: PythonObject,
              mut pin: ArrayPin) raises -> ArrayMetadata:
    var view = classical_view(source, context, name)
    var shape = array_shape_once(view, context)
    if len(shape) != 2 or shape[0] != degree:
        raise Error("ValueError: PolynomialCountSketch hash tables must match degree")
    var result = array_metadata_once(view, shape^, name, context, pin)
    if result.source.kind != CAST_KIND_SIGNED or result.source.itemsize != 4 or not result.c_order:
        raise Error("TypeError: PolynomialCountSketch hash tables must be contiguous native int32 arrays")
    return result^


# `_pcs_fit` (the draw into public tables) deleted in wave 4i, lane typed-core-L4: PolynomialCountSketch.fit
# is an adapter over the XNEIGHBORS member (providers/python/xneighbors_public_door.mojo `xn_pcs_public_fit`);
# recoverable at the parent of the commit that removed it.
