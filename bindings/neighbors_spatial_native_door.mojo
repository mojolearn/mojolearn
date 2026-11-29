# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the spatial-statistics functions (lane spatial-1, 2026-11-29), reached from
bindings/neighbors_native_pack.mojo after every older neighbors operation (its one `family_xn_spatial_` prefix
test comes last, so no existing operation pays it).

`spatial_neighbors(coords, coord_type, n_neighs, radius, delaunay, n_rings, percentile, transform, set_diag,
numeric_mode, device)`, Squidpy's `gr.spatial_neighbors` for generic coordinates: UNPACK (this file: the
parameter words, the coordinates as float32 C-order rows, the binding of the call's `device`), RUN
(neighbors/spatial_run.mojo `spatial_graph_run`, the GIL released once; the graph is the x_neighbors image's
`spatial_graph` operation, x_neighbors/spatial_par.mojo), PACK (the connectivities and the distances as the CSR
records every graph function of this package reads, bindings/neighbors_graph_native_door.mojo
`csr_graph_record`).
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_type
from bindings.native_loaded_module_door import native_loaded_module
from bindings.admitted_family_door import admit_family_meta
from bindings.admitted_finite_wording import admitted_finite_wording
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_pack import family_array
from bindings.lof_provider_unpack import LofConnection
from bindings.neighbors_graph_native_door import csr_graph_record
from providers.python.array_metadata_pyapi_door import ArrayPin
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import function_device_default
from neighbors.spatial_run import SpatialGraphRequest, SpatialGraphOutcome, spatial_graph_run
from x_neighbors.spatial_par import SP_SOURCE_DELAUNAY, SP_SOURCE_KNN, SP_SOURCE_RADIUS, SP_TRANSFORM_NONE, SP_TRANSFORM_SPECTRAL

comptime _WHO = "spatial_neighbors"


def _type_name(value: PythonObject) raises -> String:
    return String(py_type(value).__name__)


def _sp_int(b: PythonObject, name: String, value: PythonObject) raises -> Int:
    """An int that is not a bool."""
    if py_type(value) is not b.int:
        raise Error("TypeError: " + _WHO + ": " + name + " must be an int, got " + _type_name(value))
    return Int(py=value)


def _sp_bool(b: PythonObject, name: String, value: PythonObject) raises -> Bool:
    if py_type(value) is not b.bool:
        raise Error("TypeError: " + _WHO + ": " + name + " must be a bool, got " + _type_name(value))
    return Bool(py=value)


def _sp_number(b: PythonObject, name: String, value: PythonObject) raises -> Float64:
    """An int (not a bool) or a float, finite and not negative, as a double."""
    if py_type(value) is not b.int and py_type(value) is not b.float:
        raise Error("TypeError: " + _WHO + ": " + name + " must be a number, got " + _type_name(value))
    var v = Float64(py=py_call(b.float, value))
    if not (v >= 0.0) or v > 1.7976931348623157e308:
        raise Error("ValueError: " + _WHO + ": " + name + " must be finite and not negative, got "
                    + String(py_call(b.repr, value)))
    return v


def neighbors_spatial_operation(model: PythonObject, operation: String, args: PythonObject,
                                context: PythonObject) raises -> PythonObject:
    if operation == "family_xn_spatial_neighbors":
        return _spatial_neighbors(args, context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def _spatial_neighbors(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (numeric_mode, coords, coord_type, n_neighs, radius, delaunay, n_rings, percentile, transform,
    set_diag, device)."""
    # UNPACK
    var b = native_loaded_module("builtins")
    classical_connect_numpy(context)
    var coord_type = args[2]
    if coord_type is not None:
        if py_type(coord_type) is not b.str:
            raise Error("TypeError: " + _WHO + ": coord_type must be None, 'generic' or 'grid'")
        var ct = String(coord_type)
        if ct == "grid":
            raise Error("NotImplementedError: " + _WHO + ": coord_type='grid' (the hexagonal or square spot "
                        "grid with n_rings) is not implemented; coord_type='generic' builds the Delaunay, "
                        "kNN or radius graph of any coordinates")
        if ct != "generic":
            raise Error("ValueError: " + _WHO + ": coord_type must be None, 'generic' or 'grid', got '" + ct + "'")
    var n_neighs = _sp_int(b, "n_neighs", args[3])
    var delaunay = _sp_bool(b, "delaunay", args[5])
    var n_rings = _sp_int(b, "n_rings", args[6])
    if n_rings != 1:
        raise Error("ValueError: " + _WHO + ": n_rings applies to coord_type='grid' only; with generic "
                    "coordinates it must be 1, got " + String(n_rings))
    var set_diag = _sp_bool(b, "set_diag", args[9])
    var transform = SP_TRANSFORM_NONE
    var tr = args[8]
    if tr is not None:
        if py_type(tr) is not b.str:
            raise Error("TypeError: " + _WHO + ": transform must be None, 'spectral' or 'cosine'")
        var name = String(tr)
        if name == "spectral":
            transform = SP_TRANSFORM_SPECTRAL
        elif name == "cosine":
            raise Error("NotImplementedError: " + _WHO + ": transform='cosine' is not implemented; use None or "
                        "'spectral'")
        else:
            raise Error("ValueError: " + _WHO + ": transform must be None, 'spectral' or 'cosine', got '"
                        + name + "'")
    var percentile = -1.0
    if args[7] is not None:
        percentile = _sp_number(b, "percentile", args[7])
        if percentile > 100.0:
            raise Error("ValueError: " + _WHO + ": percentile must be in [0, 100], got " + String(percentile))
    # radius: None, a number (the radius graph), or a pair (the radius graph of its larger end, then the
    # edges outside the pair pruned, as Squidpy's Iterable radius)
    var radius = 0.0
    var has_radius = False
    var interval = False
    var lo = 0.0
    var hi = 0.0
    var rv = args[4]
    if rv is not None:
        has_radius = True
        if py_type(rv) is b.tuple or py_type(rv) is b.list:
            if Int(py=py_call(b.len, rv)) != 2:
                raise Error("ValueError: " + _WHO + ": radius as an interval must hold two numbers")
            var r0 = _sp_number(b, "radius", rv[0])
            var r1 = _sp_number(b, "radius", rv[1])
            lo = min(r0, r1)
            hi = max(r0, r1)
            interval = True
            radius = hi
        else:
            radius = _sp_number(b, "radius", rv)
    var source = SP_SOURCE_KNN
    if delaunay:
        source = SP_SOURCE_DELAUNAY
    elif has_radius:
        source = SP_SOURCE_RADIUS
    var x_pin = ArrayPin()
    var x = admit_family_meta(args[1], 2, "coords", context, x_pin, False, True,
                              refusal=admitted_finite_wording(_WHO, "coords"))
    var n = x.shape[0]
    var d = x.shape[1]
    if n < 1:
        raise Error("ValueError: " + _WHO + ": coords must hold at least one point")
    if d != 2:
        raise Error("NotImplementedError: " + _WHO + ": coords must have two columns (x, y); got "
                    + String(d) + ". Three-dimensional coordinates are not implemented")
    if source == SP_SOURCE_KNN and (n_neighs < 1 or n_neighs > n - 1):
        raise Error("ValueError: " + _WHO + ": n_neighs must be in [1, n_points - 1] = [1, " + String(n - 1)
                    + "], got " + String(n_neighs))
    var device = function_device_default()
    if args[10] is not None:
        device = function_device_admit(args[10], _WHO, True, True, context, b)
    var binding = estimator_binding_device(device, args[0], "_mojolearn_x_neighbors", context)
    var connection = LofConnection(binding)
    var request = SpatialGraphRequest(x.source.addr, n, source, n_neighs, radius, interval, lo, hi, percentile,
                                      set_diag, transform)
    var outcome = SpatialGraphOutcome()
    # RUN
    with GILReleased(Python()):
        outcome = spatial_graph_run(connection.driver, request)
    _ = x  # keep the admitted coordinates alive through the native call above
    _ = x_pin
    # PACK
    var conn = _csr(outcome.conn_indptr, outcome.conn_indices, outcome.conn_data, outcome.conn_nnz, n, context)
    var dist = _csr(outcome.dist_indptr, outcome.dist_indices, outcome.dist_data, outcome.dist_nnz, n, context)
    _ = outcome^
    _ = connection^
    return Python.tuple(conn, dist)


def _csr(indptr: List[Int32], indices: List[Int32], data: List[Float32], nnz: Int, n: Int,
         context: PythonObject) raises -> PythonObject:
    """One finished CSR (native scratch) as the package's CSR record: indptr and indices int32, data float32."""
    var ip = family_array(Python.tuple(n + 1), "<i4", context)
    var ix = family_array(Python.tuple(nnz), "<i4", context)
    var dv = family_array(Python.tuple(nnz), "<f4", context)
    unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(ip))),
                  src=indptr.unsafe_ptr(), count=n + 1)
    if nnz > 0:
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(ix))),
                      src=indices.unsafe_ptr(), count=nnz)
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](
                          unsafe_from_address=Int(py=classical_address(dv))),
                      src=data.unsafe_ptr(), count=nnz)
    return csr_graph_record(dv, ix, ip, n, n)
