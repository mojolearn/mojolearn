# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the spatial-statistics functions (lane spatial-1, 2026-11-29), reached from
bindings/neighbors_native_pack.mojo after every older neighbors operation (its one `family_xn_spatial_` prefix
test comes last, so no existing operation pays it).

`spatial_neighbors(coords, coord_type, n_neighs, radius, delaunay, n_rings, percentile, transform, set_diag,
numeric_mode, device)`, Squidpy's `gr.spatial_neighbors` (generic and, lane spatial-3, grid coordinates; 2-D
and 3-D points; transform None / spectral / cosine): UNPACK (this file: the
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
from providers.python.array_metadata_pyapi_door import ArrayPin, ArrayMetadata
from bindings.py_balanced import py_setitem
from bindings.neighbors_graph_native_door import _Csr, _csr_lists, _adjacency, _csr_of_dense
from bindings.host_sparse_native_door import host_sparse_format, host_sparse_dense
from bindings.cfb_spectral_admit_unpack import _as_i32
from neighbors.spatial_stats_run import AutocorrRunRequest, AutocorrOutcome, spatial_autocorr_run
from neighbors.spatial_stats_run import (
    RipleyRunRequest, RipleyOutcome, spatial_ripley_run, NhoodRunRequest, NhoodOutcome, spatial_nhood_run,
    CooccurRunRequest, CooccurOutcome, spatial_cooccur_run,
)
from bindings.admitted_family_door import admit_family
from bindings.classical_labels_door import classical_encode_labels
from x_neighbors.spatial_stats_words import (
    RP_MODE_F, RP_MODE_G, RP_MODE_L, RP_MODE_K, RP_CORR_SQUIDPY, RP_CORR_NONE, RP_CORR_BORDER, RP_CORR_ISOTROPIC,
    RP_CORR_TRANSLATION, RP_WINDOW_HULL, RP_WINDOW_BBOX, RP_WINDOW_GIVEN, M_AREA,
)
from x_neighbors.spatial_stats_words import (
    SA_MORAN, SA_GEARY, SA_ALT_SQUIDPY, SA_ALT_TWO_SIDED, SA_ALT_LESS, SA_ALT_GREATER, SA_CORR_NONE, SA_CORR_BH,
    SA_CORR_BONFERRONI, SA_R_STAT, SA_R_PNORM, SA_R_VNORM, SA_R_PRAND, SA_R_VRAND, SA_R_PZSIM, SA_R_PSIM, SA_R_VSIM,
    SA_R_ADJ,
)
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import function_device_default
from neighbors.spatial_run import SpatialGraphRequest, SpatialGraphOutcome, spatial_graph_run
from x_neighbors.spatial_par import SP_SOURCE_DELAUNAY, SP_SOURCE_KNN, SP_SOURCE_RADIUS, SP_TRANSFORM_NONE, SP_TRANSFORM_SPECTRAL
from x_neighbors.spatial_par import SP_TRANSFORM_COSINE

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
    # lane spatial-2 (2026-11-29): the spatial statistics, after spatial_neighbors (it pays none of these compares)
    if operation == "family_xn_spatial_autocorr":
        return _spatial_autocorr(args, context)
    if operation == "family_xn_spatial_ripley":
        return _ripley(args, context)
    if operation == "family_xn_spatial_nhood_enrichment":
        return _nhood_enrichment(args, context)
    if operation == "family_xn_spatial_co_occurrence":
        return _co_occurrence(args, context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def _spatial_neighbors(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (numeric_mode, coords, coord_type, n_neighs, radius, delaunay, n_rings, percentile, transform,
    set_diag, device)."""
    # UNPACK
    var b = native_loaded_module("builtins")
    classical_connect_numpy(context)
    var coord_type = args[2]
    # coord_type None resolves as Squidpy's: 'grid' when the AnnData holds a spatial image entry
    # (`adata.uns['spatial']`, Visium), else 'generic'; coordinates given as an array carry no such entry, so
    # None is 'generic' (lane spatial-3, 2026-11-29: no sniffing of the coordinates beyond that rule)
    var grid = False
    if coord_type is not None:
        if py_type(coord_type) is not b.str:
            raise Error("TypeError: " + _WHO + ": coord_type must be None, 'generic' or 'grid'")
        var ct = String(coord_type)
        if ct == "grid":
            grid = True
        elif ct != "generic":
            raise Error("ValueError: " + _WHO + ": coord_type must be None, 'generic' or 'grid', got '" + ct + "'")
    var n_neighs = _sp_int(b, "n_neighs", args[3])
    var delaunay = _sp_bool(b, "delaunay", args[5])
    var n_rings = _sp_int(b, "n_rings", args[6])
    if grid:
        if n_rings < 1:
            raise Error("ValueError: " + _WHO + ": n_rings must be at least 1, got " + String(n_rings))
    elif n_rings != 1:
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
            transform = SP_TRANSFORM_COSINE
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
    elif has_radius and not grid:
        source = SP_SOURCE_RADIUS
    if grid:
        # Squidpy's grid builds the kNN (or Delaunay) rings; its radius prunes generic coordinates only, so for
        # the grid it is accepted and has no effect (documented). A percentile with grid coordinates Squidpy
        # refuses (api-gaps-sc 2026-11-29; squidpy gr/_build.py:98-102), and so do we.
        if percentile >= 0.0:
            raise Error("ValueError: " + _WHO + ": percentile is not supported for grid coordinates; it only "
                        "applies to generic (non-grid) graphs")
        interval = False
    var x_pin = ArrayPin()
    var x = admit_family_meta(args[1], 2, "coords", context, x_pin, False, True,
                              refusal=admitted_finite_wording(_WHO, "coords"))
    var n = x.shape[0]
    var d = x.shape[1]
    if n < 1:
        raise Error("ValueError: " + _WHO + ": coords must hold at least one point")
    if d != 2 and d != 3:
        raise Error("NotImplementedError: " + _WHO + ": coords must have two columns (x, y) or three (x, y, z); "
                    "got " + String(d))
    # (lane spatial-4, 2026-11-29: delaunay=True takes three columns too: the tetrahedral graph)
    if source == SP_SOURCE_KNN and (n_neighs < 1 or n_neighs > n - 1):
        raise Error("ValueError: " + _WHO + ": n_neighs must be in [1, n_points - 1] = [1, " + String(n - 1)
                    + "], got " + String(n_neighs))
    var device = function_device_default()
    if args[10] is not None:
        device = function_device_admit(args[10], _WHO, True, True, context, b)
    var binding = estimator_binding_device(device, args[0], "_mojolearn_x_neighbors", context)
    var connection = LofConnection(binding)
    var request = SpatialGraphRequest(x.source.addr, n, source, n_neighs, radius, interval, lo, hi, percentile,
                                      set_diag, transform, d, grid, n_rings)
    var outcome = SpatialGraphOutcome()
    # RUN
    try:
        with GILReleased(Python()):
            outcome = spatial_graph_run(connection.driver, request)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x_pin
        _ = connection
        raise released_error^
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


# ====================================================================== spatial statistics (lane spatial-2)
def _sp_text(b: PythonObject, name: String, value: PythonObject, choices: String) raises -> String:
    if py_type(value) is not b.str:
        raise Error("TypeError: " + name + " must be one of " + choices + ", got " + _type_name(value))
    return String(value)


def _sp_graph(source: PythonObject, context: PythonObject) raises -> _Csr:
    """The connectivities in the forms every graph function of this package admits (neighbors_graph_native_door
    `_csr_lists`: a CSR record, a SciPy sparse matrix read from its stored buffers, an (indptr, indices, n) tuple
    or a dense square matrix), with their weights (float32; None for the tuple form: every weight 1)."""
    var csr = _csr_lists(source, True, context)
    if csr.present:
        return csr^
    var a = _adjacency(source, context)
    var n = Int(py=a.shape[0])
    var grouped = _csr_of_dense(a, n, True, context)
    return _Csr(True, grouped[0], grouped[1], grouped[2], n)


def _sp_values(source: PythonObject, context: PythonObject, mut pin: ArrayPin) raises -> ArrayMetadata:
    """X as float32 C-order rows: a SciPy sparse matrix densified natively from its stored buffers
    (bindings/host_sparse_native_door.mojo `host_sparse_dense`), anything else admitted as an array."""
    var fmt = host_sparse_format(source)
    if fmt.byte_length() > 0:
        var dense = host_sparse_dense(source, fmt, context)
        return admit_family_meta(dense, 2, "X", context, pin)
    return admit_family_meta(source, 2, "X", context, pin)


def _f32_column(values: List[Float32], offset: Int, m: Int, context: PythonObject) raises -> PythonObject:
    var arr = family_array(Python.tuple(m), "<f4", context)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(arr))),
                  src=values.unsafe_ptr() + offset, count=m)
    return arr


def _spatial_autocorr(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (numeric_mode, X, connectivities, genes, mode, transformation, n_perms, two_tailed, corr_method,
    seed, alternative, n_jobs, backend, show_progress_bar, device). Squidpy's `gr.spatial_autocorr` with the
    values and the graph as arguments."""
    comptime who = "spatial_autocorr"
    # UNPACK
    var b = native_loaded_module("builtins")
    classical_connect_numpy(context)
    var mode_name = _sp_text(b, who + ": mode", args[4], "'moran', 'geary'")
    var mode: Int
    if mode_name == "moran":
        mode = SA_MORAN
    elif mode_name == "geary":
        mode = SA_GEARY
    else:
        raise Error("ValueError: " + who + ": mode must be 'moran' or 'geary', got '" + mode_name + "'")
    if py_type(args[5]) is not b.bool:
        raise Error("TypeError: " + who + ": transformation must be a bool, got " + _type_name(args[5]))
    var transform = Bool(py=args[5])
    var n_perms = 0
    if args[6] is not None:
        if py_type(args[6]) is not b.int:
            raise Error("TypeError: " + who + ": n_perms must be None or an int, got " + _type_name(args[6]))
        n_perms = Int(py=args[6])
        if n_perms < 1:
            raise Error("ValueError: " + who + ": n_perms must be None or at least 1, got " + String(n_perms))
    if py_type(args[7]) is not b.bool:
        raise Error("TypeError: " + who + ": two_tailed must be a bool, got " + _type_name(args[7]))
    var two_tailed = Bool(py=args[7])
    var corr = SA_CORR_NONE
    var corr_name = String("")
    if args[8] is not None:
        corr_name = _sp_text(b, who + ": corr_method", args[8], "None, 'fdr_bh', 'bonferroni'")
        if corr_name == "fdr_bh":
            corr = SA_CORR_BH
        elif corr_name == "bonferroni":
            corr = SA_CORR_BONFERRONI
        else:
            raise Error("ValueError: " + who + ": corr_method '" + corr_name + "' is not supported; use None, "
                        "'fdr_bh' (Benjamini-Hochberg) or 'bonferroni'")
    var seed = 0
    if args[9] is not None:
        if py_type(args[9]) is not b.int:
            raise Error("TypeError: " + who + ": seed must be None or an int, got " + _type_name(args[9]))
        seed = Int(py=args[9])
        if seed < 0:
            raise Error("ValueError: " + who + ": seed must not be negative, got " + String(seed))
    var alternative = SA_ALT_SQUIDPY
    if args[10] is not None:
        var alt = _sp_text(b, who + ": alternative", args[10], "None, 'two-sided', 'greater', 'less'")
        if alt == "two-sided":
            alternative = SA_ALT_TWO_SIDED
        elif alt == "greater":
            alternative = SA_ALT_GREATER
        elif alt == "less":
            alternative = SA_ALT_LESS
        else:
            raise Error("ValueError: " + who + ": alternative must be None, 'two-sided', 'greater' or 'less', got '"
                        + alt + "'")
        if two_tailed:
            raise Error("ValueError: " + who + ": give two_tailed=True or alternative, not both (alternative="
                        "'two-sided' is the two-tailed test)")
    # n_jobs, backend, show_progress_bar: accepted with any value (Squidpy's parallel backend and progress bar);
    # the work always runs as one set of launches over the whole device, so they have no effect (docstring)
    if args[11] is not None and py_type(args[11]) is not b.int:
        raise Error("TypeError: " + who + ": n_jobs must be None or an int, got " + _type_name(args[11]))
    if py_type(args[12]) is not b.str:
        raise Error("TypeError: " + who + ": backend must be a str, got " + _type_name(args[12]))
    if py_type(args[13]) is not b.bool:
        raise Error("TypeError: " + who + ": show_progress_bar must be a bool, got " + _type_name(args[13]))
    var csr = _sp_graph(args[2], context)
    var n = csr.n
    var nnz = Int(py=csr.indices.shape[0])
    if n < 2:
        raise Error("ValueError: " + who + ": the connectivities must hold at least two cells, got " + String(n))
    if nnz < 1:
        raise Error("ValueError: " + who + ": the connectivities hold no edge")
    var x_pin = ArrayPin()
    var x = _sp_values(args[1], context, x_pin)
    if x.shape[0] != n:
        raise Error("ValueError: " + who + ": X has " + String(x.shape[0]) + " rows but the connectivities have "
                    + String(n) + " cells")
    var mf = x.shape[1]
    var cols = PythonObject(None)
    var m = mf
    if args[3] is not None:
        cols = _as_i32(args[3], "genes", context)
        m = Int(py=cols.shape[0])
    if m < 1:
        raise Error("ValueError: " + who + ": there is no feature to test (X has no column or genes is empty)")
    var device = function_device_default()
    if args[14] is not None:
        device = function_device_admit(args[14], who, True, True, context, b)
    var binding = estimator_binding_device(device, args[0], "_mojolearn_x_neighbors", context)
    var connection = LofConnection(binding)
    var has_vals = csr.vals is not None
    var request = AutocorrRunRequest(Int(py=classical_address(csr.indptr)), Int(py=classical_address(csr.indices)),
                                     Int(py=classical_address(csr.vals)) if has_vals else 0, x.source.addr,
                                     Int(py=classical_address(cols)) if args[3] is not None else 0, n, nnz, mf, m,
                                     mode, transform, n_perms, seed, two_tailed, alternative, corr)
    var outcome = AutocorrOutcome()
    # RUN
    try:
        with GILReleased(Python()):
            outcome = spatial_autocorr_run(connection.driver, request)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x_pin
        _ = csr
        _ = connection
        _ = cols
        raise released_error^
    _ = x  # keep the admitted values alive through the native call above
    _ = x_pin
    _ = csr^
    _ = cols
    # PACK: Squidpy's columns (the DataFrame's, rows in its sort_values order), the feature column of each row
    var result = Python.dict()
    var order = family_array(Python.tuple(m), "<i4", context)
    unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(order))),
                  src=outcome.order.unsafe_ptr(), count=m)
    py_setitem(result, "genes", order)
    ref v = outcome.values
    py_setitem(result, "I" if mode == SA_MORAN else "C", _f32_column(v, SA_R_STAT * m, m, context))
    py_setitem(result, "pval_norm", _f32_column(v, SA_R_PNORM * m, m, context))
    py_setitem(result, "var_norm", _f32_column(v, SA_R_VNORM * m, m, context))
    if n_perms > 0:
        py_setitem(result, "pval_z_sim", _f32_column(v, SA_R_PZSIM * m, m, context))
        py_setitem(result, "pval_sim", _f32_column(v, SA_R_PSIM * m, m, context))
        py_setitem(result, "var_sim", _f32_column(v, SA_R_VSIM * m, m, context))
    py_setitem(result, "pval_rand", _f32_column(v, SA_R_PRAND * m, m, context))
    py_setitem(result, "var_rand", _f32_column(v, SA_R_VRAND * m, m, context))
    if corr != SA_CORR_NONE:
        py_setitem(result, "pval_norm_" + corr_name, _f32_column(v, (SA_R_ADJ + 0) * m, m, context))
        if n_perms > 0:
            py_setitem(result, "pval_z_sim_" + corr_name, _f32_column(v, (SA_R_ADJ + 2) * m, m, context))
            py_setitem(result, "pval_sim_" + corr_name, _f32_column(v, (SA_R_ADJ + 3) * m, m, context))
        py_setitem(result, "pval_rand_" + corr_name, _f32_column(v, (SA_R_ADJ + 1) * m, m, context))
    _ = outcome^
    _ = connection^
    return result


def _sp_points(source: PythonObject, who: String, context: PythonObject, mut pin: ArrayPin) raises -> ArrayMetadata:
    """The points as float32 C-order (n, 2) rows, finite."""
    var x = admit_family_meta(source, 2, "coords", context, pin, False, True,
                              refusal=admitted_finite_wording(who, "coords"))
    if x.shape[1] != 2:
        raise Error("NotImplementedError: " + who + ": coords must have two columns (x, y); got "
                    + String(x.shape[1]))
    return x^


def _sp_whole(b: PythonObject, who: String, name: String, value: PythonObject) raises -> Int:
    """An int that is not a bool."""
    if py_type(value) is not b.int:
        raise Error("TypeError: " + who + ": " + name + " must be an int, got " + _type_name(value))
    return Int(py=value)


def _sp_real(b: PythonObject, who: String, name: String, value: PythonObject) raises -> Float64:
    """An int (not a bool) or a float, finite and not negative, as a double."""
    if py_type(value) is not b.int and py_type(value) is not b.float:
        raise Error("TypeError: " + who + ": " + name + " must be a number, got " + _type_name(value))
    var v = Float64(py=py_call(b.float, value))
    if not (v >= 0.0) or v > 1.7976931348623157e308:
        raise Error("ValueError: " + who + ": " + name + " must be finite and not negative, got "
                    + String(py_call(b.repr, value)))
    return v


def _sp_opt_int(b: PythonObject, who: String, name: String, value: PythonObject, low: Int) raises -> Int:
    """An int (not a bool) at least `low`."""
    var v = _sp_whole(b, who, name, value)
    if v < low:
        raise Error("ValueError: " + who + ": " + name + " must be at least " + String(low) + ", got " + String(v))
    return v


def _sp_seed(b: PythonObject, who: String, value: PythonObject) raises -> Int:
    """None (seed 0) or an int that is not negative."""
    if value is None:
        return 0
    return _sp_opt_int(b, who, "seed", value, 0)


def _sp_f32_2d(values: List[Float32], rows: Int, cols: Int, context: PythonObject) raises -> PythonObject:
    var arr = family_array(Python.tuple(rows, cols), "<f4", context)
    if rows * cols > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(arr))),
                      src=values.unsafe_ptr(), count=rows * cols)
    return arr


def _ripley(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (numeric_mode, coords, clusters, mode, metric, n_neigh, n_simulations, n_observations, max_dist,
    n_steps, seed, support, area, edge_correction, window, device). Squidpy's `gr.ripley` with the
    coordinates and the cluster labels as arguments, plus spatstat's K-function corrections."""
    comptime who = "ripley"
    # UNPACK
    var b = native_loaded_module("builtins")
    classical_connect_numpy(context)
    var mode_name = _sp_text(b, who + ": mode", args[3], "'F', 'G', 'L', 'K'")
    var mode: Int
    if mode_name == "F":
        mode = RP_MODE_F
    elif mode_name == "G":
        mode = RP_MODE_G
    elif mode_name == "L":
        mode = RP_MODE_L
    elif mode_name == "K":
        mode = RP_MODE_K
    else:
        raise Error("ValueError: " + who + ": mode must be 'F', 'G', 'L' or 'K', got '" + mode_name + "'")
    var metric = _sp_text(b, who + ": metric", args[4], "'euclidean'")
    if metric != "euclidean":
        raise Error("ValueError: " + who + ": metric '" + metric + "' is not supported; the distances are "
                    "euclidean (metric='euclidean')")
    var n_neigh = _sp_opt_int(b, who, "n_neigh", args[5], 1)
    var n_sims = _sp_opt_int(b, who, "n_simulations", args[6], 0)
    var n_obs = _sp_opt_int(b, who, "n_observations", args[7], 1)
    var max_dist = -1.0
    if args[8] is not None:
        max_dist = _sp_real(b, who, "max_dist", args[8])
    var seed = _sp_seed(b, who, args[10])
    var support = PythonObject(None)
    var steps: Int
    if args[11] is not None:
        support = admit_family(args[11], 1, "support", context).array
        steps = Int(py=support.shape[0])
        if steps < 2:
            raise Error("ValueError: " + who + ": support must hold at least two radii")
    else:
        steps = _sp_opt_int(b, who, "n_steps", args[9], 2)
    var area = 0.0
    if args[12] is not None:
        area = _sp_real(b, who, "area", args[12])
        if not (area > 0.0):
            raise Error("ValueError: " + who + ": area must be positive")
    var corr = RP_CORR_SQUIDPY
    if args[13] is not None:
        var cn = _sp_text(b, who + ": edge_correction", args[13], "None, 'none', 'border', 'isotropic', 'translation'")
        if cn == "none":
            corr = RP_CORR_NONE
        elif cn == "border":
            corr = RP_CORR_BORDER
        elif cn == "isotropic":
            corr = RP_CORR_ISOTROPIC
        elif cn == "translation":
            corr = RP_CORR_TRANSLATION
        else:
            raise Error("ValueError: " + who + ": edge_correction must be None, 'none', 'border', 'isotropic' or "
                        "'translation', got '" + cn + "'")
        if mode == RP_MODE_F or mode == RP_MODE_G:
            raise Error("ValueError: " + who + ": edge_correction applies to mode 'K' and 'L' (spatstat's Kest); "
                        "mode 'F' and 'G' take None")
    var window = RP_WINDOW_HULL
    var wx0 = 0.0
    var wx1 = 0.0
    var wy0 = 0.0
    var wy1 = 0.0
    var wv = args[14]
    if wv is not None:
        if py_type(wv) is b.str:
            var wn = String(wv)
            if wn == "convex_hull":
                window = RP_WINDOW_HULL
            elif wn == "bbox":
                window = RP_WINDOW_BBOX
            else:
                raise Error("ValueError: " + who + ": window must be 'convex_hull', 'bbox' or (xmin, xmax, ymin, "
                            "ymax), got '" + wn + "'")
        elif py_type(wv) is b.tuple or py_type(wv) is b.list:
            if Int(py=py_call(b.len, wv)) != 4:
                raise Error("ValueError: " + who + ": window as a rectangle must hold (xmin, xmax, ymin, ymax)")
            window = RP_WINDOW_GIVEN
            for w in range(4):  # small-loop(the rectangle's four words)
                if py_type(wv[w]) is not b.int and py_type(wv[w]) is not b.float:
                    raise Error("TypeError: " + who + ": window's bounds must be numbers")
            wx0 = Float64(py=py_call(b.float, wv[0]))
            wx1 = Float64(py=py_call(b.float, wv[1]))
            wy0 = Float64(py=py_call(b.float, wv[2]))
            wy1 = Float64(py=py_call(b.float, wv[3]))
            if not (wx1 > wx0) or not (wy1 > wy0):
                raise Error("ValueError: " + who + ": window must have xmax > xmin and ymax > ymin")
        else:
            raise Error("TypeError: " + who + ": window must be 'convex_hull', 'bbox' or (xmin, xmax, ymin, ymax)")
    if window == RP_WINDOW_HULL and (corr == RP_CORR_ISOTROPIC or corr == RP_CORR_TRANSLATION):
        raise Error("ValueError: " + who + ": edge_correction='" + String(args[13]) + "' needs a rectangular "
                    "window; pass window='bbox' or (xmin, xmax, ymin, ymax)")
    var x_pin = ArrayPin()
    var x = _sp_points(args[1], who, context, x_pin)
    var n = x.shape[0]
    var labels = classical_encode_labels(args[2], context)
    if labels.n != n:
        raise Error("ValueError: " + who + ": coords has " + String(n) + " rows but clusters has "
                    + String(labels.n) + " labels")
    var k = Int(py=py_call(b.len, labels.classes))
    var device = function_device_default()
    if args[15] is not None:
        device = function_device_admit(args[15], who, True, True, context, b)
    var binding = estimator_binding_device(device, args[0], "_mojolearn_x_neighbors", context)
    var connection = LofConnection(binding)
    var request = RipleyRunRequest(x.source.addr, Int(py=classical_address(labels.codes)),
                                   Int(py=classical_address(support)) if args[11] is not None else 0, n, k, mode,
                                   n_neigh, n_sims, n_obs, steps, seed, corr, window, max_dist, area, wx0, wx1, wy0,
                                   wy1)
    var outcome = RipleyOutcome()
    # RUN
    try:
        with GILReleased(Python()):
            outcome = spatial_ripley_run(connection.driver, request)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x_pin
        _ = connection
        _ = labels
        _ = support
        raise released_error^
    _ = x  # keep the admitted inputs alive through the native call above
    _ = x_pin
    _ = support
    # PACK: Squidpy's result (its long tables as their wide arrays)
    var result = Python.dict()
    py_setitem(result, mode_name + "_stat", _sp_f32_2d(outcome.obs, k, steps, context))
    py_setitem(result, "sims_stat", _sp_f32_2d(outcome.sims, n_sims, steps, context))
    py_setitem(result, "bins", _f32_column(outcome.support, 0, steps, context))
    py_setitem(result, "pvalues", _sp_f32_2d(outcome.pvalues, k, steps, context))
    py_setitem(result, "clusters", labels.classes)
    py_setitem(result, "area", PythonObject(Float64(outcome.meta[M_AREA])))
    _ = outcome^
    _ = labels^
    _ = connection^
    return result


def _nhood_enrichment(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (numeric_mode, clusters, connectivities, libraries, n_perms, numba_parallel, seed, n_jobs, backend,
    show_progress_bar, device, normalization, min_cell_count, handle_nan). Squidpy's `gr.nhood_enrichment` with
    the labels and the graph as arguments."""
    comptime who = "nhood_enrichment"
    # UNPACK
    var b = native_loaded_module("builtins")
    classical_connect_numpy(context)
    # api-gaps-sc (2026-11-29): Squidpy 1.8.4's normalization, min_cell_count and handle_nan (squidpy
    # gr/_nhood.py:321-323), each read once per call. 'total' divides every count by its index cluster's size,
    # which the permutations keep, so Squidpy's z-score and its returned raw count are those of 'none'
    # (gr/_nhood.py:348-350, 535-539); 'conditional' and a positive min_cell_count are not built.
    var normalization = _sp_text(b, "normalization", args[11], "'none', 'total'")
    if normalization == "conditional":
        raise Error("ValueError: " + who + ": normalization='conditional' (Squidpy's COZI ratio) is not "
                    "supported; use 'none' or 'total'")
    if normalization != "none" and normalization != "total":
        raise Error("ValueError: " + who + ": normalization must be 'none' or 'total', got '" + normalization + "'")
    var min_cell_count = _sp_opt_int(b, who, "min_cell_count", args[12], 0)
    if min_cell_count > 0:
        raise Error("ValueError: " + who + ": min_cell_count=" + String(min_cell_count) + " (dropping the "
                    "clusters of fewer cells) is not supported; pass 0, or drop those cells' labels first")
    var handle_nan = _sp_text(b, "handle_nan", args[13], "'keep', 'zero'")
    if handle_nan != "keep" and handle_nan != "zero":
        raise Error("ValueError: " + who + ": handle_nan must be 'keep' or 'zero', got '" + handle_nan + "'")
    var n_perms = _sp_opt_int(b, who, "n_perms", args[4], 1)
    if py_type(args[5]) is not b.bool:
        raise Error("TypeError: " + who + ": numba_parallel must be a bool, got " + _type_name(args[5]))
    var seed = _sp_seed(b, who, args[6])
    if args[7] is not None and py_type(args[7]) is not b.int:
        raise Error("TypeError: " + who + ": n_jobs must be None or an int, got " + _type_name(args[7]))
    if py_type(args[8]) is not b.str:
        raise Error("TypeError: " + who + ": backend must be a str, got " + _type_name(args[8]))
    if py_type(args[9]) is not b.bool:
        raise Error("TypeError: " + who + ": show_progress_bar must be a bool, got " + _type_name(args[9]))
    var csr = _sp_graph(args[2], context)
    var n = csr.n
    var nnz = Int(py=csr.indices.shape[0])
    var labels = classical_encode_labels(args[1], context)
    if labels.n != n:
        raise Error("ValueError: " + who + ": the connectivities have " + String(n) + " cells but clusters has "
                    + String(labels.n) + " labels")
    var k = Int(py=py_call(b.len, labels.classes))
    var libs = PythonObject(None)
    var has_libs = args[3] is not None
    if has_libs:
        var lib_labels = classical_encode_labels(args[3], context)
        if lib_labels.n != n:
            raise Error("ValueError: " + who + ": libraries has " + String(lib_labels.n) + " labels for " + String(n)
                        + " cells")
        libs = lib_labels.codes
    if nnz < 1:
        raise Error("ValueError: " + who + ": the connectivities hold no edge")
    var device = function_device_default()
    if args[10] is not None:
        device = function_device_admit(args[10], who, True, True, context, b)
    var binding = estimator_binding_device(device, args[0], "_mojolearn_x_neighbors", context)
    var connection = LofConnection(binding)
    var request = NhoodRunRequest(Int(py=classical_address(csr.indptr)), Int(py=classical_address(csr.indices)),
                                  Int(py=classical_address(labels.codes)),
                                  Int(py=classical_address(libs)) if has_libs else 0, n, nnz, k, n_perms, seed)
    var outcome = NhoodOutcome()
    # RUN
    try:
        with GILReleased(Python()):
            outcome = spatial_nhood_run(connection.driver, request)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = csr
        _ = connection
        _ = libs
        _ = labels
        raise released_error^
    _ = csr^  # keep the admitted inputs alive through the native call above
    _ = libs
    # PACK: Squidpy's (zscore, count)
    if handle_nan == "zero":
        # Squidpy's `np.nan_to_num(zscore, nan=0.0)` (gr/_nhood.py:519-520), only for callers who ask
        for t in range(k * k):  # small-loop(the K x K result cells)
            if outcome.zscore[t] != outcome.zscore[t]:
                outcome.zscore[t] = Float32(0)
    var z = _sp_f32_2d(outcome.zscore, k, k, context)
    var c = family_array(Python.tuple(k, k), "<i4", context)
    unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(c))),
                  src=outcome.count.unsafe_ptr(), count=k * k)
    _ = outcome^
    _ = labels^
    _ = connection^
    return Python.tuple(z, c)


def _co_occurrence(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (numeric_mode, coords, clusters, interval, n_splits, n_jobs, backend, show_progress_bar, device).
    Squidpy's `gr.co_occurrence` with the coordinates and the labels as arguments."""
    comptime who = "co_occurrence"
    # UNPACK
    var b = native_loaded_module("builtins")
    classical_connect_numpy(context)
    var given = PythonObject(None)
    var steps: Int
    var has_given = False
    if py_type(args[3]) is b.int:
        steps = Int(py=args[3])
        if steps < 2:
            raise Error("ValueError: " + who + ": interval must be at least 2, got " + String(steps))
    else:
        given = admit_family(args[3], 1, "interval", context).array
        steps = Int(py=given.shape[0])
        has_given = True
        if steps < 2:
            raise Error("ValueError: " + who + ": interval must hold at least two values")
    if args[4] is not None:
        var splits = _sp_whole(b, who, "n_splits", args[4])
        if splits != 1:
            raise Error("ValueError: " + who + ": n_splits=" + String(splits) + " is not supported: the pairs are "
                        "counted without the n x n distance matrix, so no split is needed; Squidpy's average of "
                        "split scores differs from the score. Use None or 1")
    if args[5] is not None and py_type(args[5]) is not b.int:
        raise Error("TypeError: " + who + ": n_jobs must be None or an int, got " + _type_name(args[5]))
    if py_type(args[6]) is not b.str:
        raise Error("TypeError: " + who + ": backend must be a str, got " + _type_name(args[6]))
    if py_type(args[7]) is not b.bool:
        raise Error("TypeError: " + who + ": show_progress_bar must be a bool, got " + _type_name(args[7]))
    var x_pin = ArrayPin()
    var x = _sp_points(args[1], who, context, x_pin)
    var n = x.shape[0]
    if n < 2:
        raise Error("ValueError: " + who + ": coords must hold at least two points")
    var labels = classical_encode_labels(args[2], context)
    if labels.n != n:
        raise Error("ValueError: " + who + ": coords has " + String(n) + " rows but clusters has "
                    + String(labels.n) + " labels")
    var k = Int(py=py_call(b.len, labels.classes))
    var device = function_device_default()
    if args[8] is not None:
        device = function_device_admit(args[8], who, True, True, context, b)
    var binding = estimator_binding_device(device, args[0], "_mojolearn_x_neighbors", context)
    var connection = LofConnection(binding)
    var request = CooccurRunRequest(x.source.addr, Int(py=classical_address(labels.codes)),
                                    Int(py=classical_address(given)) if has_given else 0, n, k, steps)
    var outcome = CooccurOutcome()
    # RUN
    try:
        with GILReleased(Python()):
            outcome = spatial_cooccur_run(connection.driver, request)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = given
        _ = x_pin
        _ = connection
        _ = labels
        raise released_error^
    _ = x  # keep the admitted inputs alive through the native call above
    _ = x_pin
    _ = given
    # PACK: Squidpy's (occ, interval)
    var occ = family_array(Python.tuple(k, k, steps - 1), "<f4", context)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(occ))),
                  src=outcome.occ.unsafe_ptr(), count=k * k * (steps - 1))
    var interval = _f32_column(outcome.interval, 0, steps, context)
    _ = outcome^
    _ = labels^
    _ = connection^
    return Python.tuple(occ, interval)
