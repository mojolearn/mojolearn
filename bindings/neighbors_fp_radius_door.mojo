# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`RadiusNeighbors` on the fingerprint metrics (lane chem-graph-3,
2026-11-29): metric='tanimoto' (alias 'jaccard') on bit-packed integer words
or boolean rows, metric='minmax' on non-negative counts, by brute force over
the x_neighbors fingerprint operations (neighbors/fp_run.mojo), the same bits
on every column.

THE ROUTE COSTS THE OLDER METRICS NOTHING INSIDE A LOOP:
  * fit: `radius_fit` (providers/python/radius_public_lifecycle_pyapi_door.mojo)
    asks `radius_fp_metric_code` once per fit, before the float32 admission
    of the older metrics (so the caller's integer words are never cast); a
    fingerprint fit stores the admitted rows in `_fp_index` and leaves
    `_index` None.
  * queries: a model fitted on an older metric always holds `_index`, so a
    query reaches `radius_fp_query` only from the branch where the older code
    raised "fit the estimator before radius_neighbors"
    (bindings/parallel_neighbor_worker_door.mojo `_radius`).

UNPACK / RUN / PACK: the rows are admitted by
bindings/fingerprint_input_unpack.mojo; RUN is neighbors/fp_run.mojo
(`fp_radius_count_run`, `fp_radius_emit_run` straight into the output
arrays, no copy) and, for sort_results, the x_neighbors segmented row sort the
older metrics use (`radius_sort_run`); PACK is the CSR triple `_radius`
returns, which `neighbor_radius_rows` turns into the ragged rows.

Not here: save / load (refused by the archive schema's `_index` step with the
reason) and the parallel shard wrappers (they read `_index`).
"""
from std.math import isfinite
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem
from bindings.family_common_pack import family_array
from bindings.classical_arrays_door import classical_address, classical_is_array
from bindings.classical_pandas_door import classical_admit_value
from bindings.classical_archive_read_door import _archive_builtin_repr
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.lof_provider_unpack import LofConnection
from bindings.fingerprint_input_unpack import FpInput, fp_input
from bindings.neighbors_fp_knn_door import _fp_xn_binding
from bindings.parallel_neighbor_worker_run import neighbor_radius_admit, neighbor_sort_admit
from neighbors.fp_run import (
    FpRows, fp_knn_metric_code, fp_knn_metric_word, fp_admit_run, fp_fitted_width_check, fp_radius_request_check,
    fp_radius_cells,
)
from x_neighbors.fp_items import FP_MINMAX
# Audit lane L4e (wave 6): the query's two passes on the estimator's member state.
from bindings.neighbors_knn_native_door import _knn_held, knn_member_kind
from bindings.member_held_view_door import MemberHeldView
from core.member_abi import (
    MemberMatrix, member_call, member_call_of, MEMBER_OP_PREDICT, MEMBER_I32, MEMBER_I64, MEMBER_FAMILY_QUERY,
)
from core.neighbors_member import (
    NB_ROUTE_DOOR, NB_QUERY_RADIUS_COUNT, NB_QUERY_RADIUS_FILL, NB_RADIUS_SELF, NB_RADIUS_SORT,
)


def radius_fp_metric_code(metric: PythonObject) raises -> Int:
    """The k-NN fingerprint metric code (neighbors/fp_run.mojo
    KNN_DIST_FP_*) of the `metric` setting, -1 for every other value. Asked
    once per fit; a non-string is left to the older refusals."""
    if py_type(metric) is not builtin_types()[].t_str:
        return -1
    return fp_knn_metric_code(String(py=py_call(metric.lower)))


def radius_fp_refusals(settings: PythonObject, cls_name: String) raises:
    """`RadiusNeighbors.fit`'s refusals under a fingerprint metric, by name,
    in the older metrics' order (metric, then algorithm, then radius): `p` is
    inert unless left at 2; the search is brute force, so 'auto' and 'brute'
    are accepted; the radius is positive and finite."""
    var b = builtin_types()
    var head = "mojolearn " + cls_name + ": "
    var metric = settings["metric"]
    var shown = _archive_builtin_repr(metric)
    var p = settings["p"]
    var is_default = False
    if py_type(p) is not b[].t_bool:
        try:
            is_default = Float64(py=py_call(b[].t_float, p)) == 2.0
        except:
            is_default = False
    if not is_default:
        raise Error(head + "p is read only by metric='minkowski' (or 'lp'); metric=" + shown + " never reads it, "
                    + "so p=" + _archive_builtin_repr(p) + " would change nothing. Leave p at its default (2).")
    var algorithm = settings["algorithm"]
    if not (py_type(algorithm) is b[].t_str and (String(algorithm) == "auto" or String(algorithm) == "brute")):
        raise Error(head + "algorithm=" + _archive_builtin_repr(algorithm) + " is refused with metric=" + shown
                    + ". The fingerprint metrics are searched by brute force (every query row against every "
                    + "fitted row), so 'auto' and 'brute' are the two accepted; the random ball cover ('rbc') "
                    + "carries the Minkowski family only, and 'kd_tree' / 'ball_tree' are not built")
    var radius = settings["radius"]
    var value = Float64(py=py_call(b[].t_float, radius))
    if not isfinite(value) or value <= 0:
        raise Error(head + "radius=" + _archive_builtin_repr(radius) + " is refused; it must be positive and "
                    + "finite")


def radius_fp_store(model: PythonObject, fields: PythonObject, x: FpInput, code: Int, cls_name: String,
                    context: PythonObject) raises:
    """The fingerprint fit's state: the MinMax counts checked once here (the
    queries never re-check the fitted rows), the admitted rows held as
    `_fp_index` (the caller's words by reference when they need no
    conversion), `_index` and the older metrics' resolved words None."""
    var metric = fp_knn_metric_word(code)
    if metric == FP_MINMAX:
        var connection = LofConnection(_fp_xn_binding(model, context))
        var rows = FpRows(x.buf.addr, x.buf.addr, x.rows, x.rows, x.width, metric)
        try:
            with GILReleased(Python()):
                fp_admit_run(connection.driver, rows, cls_name)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = connection
            raise released_error^
        _ = connection^
    py_setitem(fields, "_index", PythonObject(None))
    py_setitem(fields, "_metric_value", PythonObject(None))
    py_setitem(fields, "_metric_arg", PythonObject(None))
    py_setitem(fields, "_fp_index", x.buf.keep)
    py_setitem(fields, "_fp_metric", PythonObject(metric))
    py_setitem(fields, "_fp_width", PythonObject(x.width))
    py_setitem(fields, "n_samples_fit_", PythonObject(x.rows))
    py_setitem(fields, "n_features_in_", PythonObject(x.buf.shape[1]))


def _flag(value: PythonObject, context: PythonObject) raises -> Bool:
    """Native scalar truth (NumPy bool included), refusing a Python-defined
    `__bool__` before it can run (the older query's `_flag`)."""
    host_inference_scalar(value, context, True)
    return Bool(py=value)


def _fp_radius_triple(model: PythonObject, binding: PythonObject, rows: FpRows, r: Float64, sort: Bool,
                      distances: Bool, self_query: Bool, radius_family: Bool, member_kind: Int,
                      mut held: MemberHeldView, cls_name: String, context: PythonObject) raises -> PythonObject:
    """UNPACK and PACK of one radius query over admitted rows: the CSR triple `(row offsets int32 [nq + 1],
    ids int64 [nnz], distances float32 [nnz], return_distance)` of the older query. RUN (audit lane L4e,
    wave 6): the two passes on the estimator's member state (core/neighbors_member.mojo
    NB_QUERY_RADIUS_COUNT / _FILL on its fingerprint route, moved from here unchanged: the query's MinMax
    admission and the counts, then the emit, the optional row sort, the widening), each with the GIL released,
    around the allocation the count sizes. The counting pass's per-cell offsets (the plan the emit reads)
    are this call's buffer, kept here between the passes as the plan was; the x_neighbors entry is the
    state's (connected once per state, where this door connected it per query)."""
    fp_radius_request_check(cls_name, rows, r)
    var nq = rows.n
    var ptr = family_array(Python.tuple(nq + 1), "<i4", context)
    var off = List[Int32](length=max(fp_radius_cells(rows), 1), fill=Int32(0))
    var fields = py_fields(model)
    held = _knn_held(model, binding, fields,
                     member_kind if member_kind >= 0 else knn_member_kind(fields, radius_family), 0, context)
    var family = 0
    if self_query:
        family |= NB_RADIUS_SELF
    if sort:
        family |= NB_RADIUS_SORT
    var option: Array[Float64, 7] = [0.0, r, 0.0, 0.0, 0.0, 0.0, Float64(family)]
    var call = member_call_of(held.plan, held.state)
    call.params = Int(option.unsafe_ptr())
    call.param_count = 7
    call.block = NB_QUERY_RADIUS_COUNT
    call.x = MemberMatrix(rows.x, nq, rows.width)
    call.y = MemberMatrix(Int(py=classical_address(ptr)), 1, nq + 1, MEMBER_I32)
    call.column_index = MemberMatrix(Int(off.unsafe_ptr()), 1, len(off), MEMBER_I32)
    call.flags = NB_ROUTE_DOOR | MEMBER_FAMILY_QUERY
    try:
        with GILReleased(Python()):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = ptr
        raise released_error^
    var nnz = Int(call.value)
    var dist = family_array(Python.tuple(nnz), "<f4", context)
    var wide = family_array(Python.tuple(nnz), "<i8", context)
    option[4] = Float64(nnz)
    call.block = NB_QUERY_RADIUS_FILL
    call.dst = MemberMatrix(Int(py=classical_address(wide)), 1, max(nnz, 1), MEMBER_I64)
    call.weights = MemberMatrix(Int(py=classical_address(dist)), 1, max(nnz, 1))
    try:
        with GILReleased(Python()):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = wide
        _ = dist
        _ = ptr
        raise released_error^
    _ = option  # the member read the words by address
    _ = len(off)  # the plan's offsets, read by both passes
    _ = held.keeper
    return Python.tuple(ptr, wide, dist, distances)


def radius_fp_query(model: PythonObject, source: PythonObject, kwargs: PythonObject, binding: PythonObject,
                    radius_family: Bool, member_kind: Int, mut held: MemberHeldView,
                    context: PythonObject) raises -> PythonObject:
    """`radius_neighbors(X, radius, return_distance, sort_results)` on a
    fingerprint fit, as the CSR triple of `_radius`. `X=None` queries the
    fitted rows (each row in its own list, as the older metrics). `binding`
    is the query's neighbors image, `radius_family` True for RadiusNeighbors
    and its estimators (the member state's kind; audit lane L4e);
    `member_kind` / `held` as `radius_query_csr`'s (lane L4f)."""
    # UNPACK: the older query's refusals, in its order
    var fields = py_fields(model)
    var cls_name = String(py_type(model).__name__)
    var radius = py_get(kwargs, "radius")
    radius = py_get(fields, "radius") if radius is None else radius
    host_inference_scalar(radius, context)
    var r = Float64(py=radius)
    neighbor_radius_admit(r)
    var distances = _flag(py_get(kwargs, "return_distance", PythonObject(True)), context)
    var sort = _flag(py_get(kwargs, "sort_results", PythonObject(False)), context)
    neighbor_sort_admit(sort, distances)
    host_inference_scalar(py_get(fields, "_fp_metric"), context)
    host_inference_scalar(py_get(fields, "_fp_width"), context)
    host_inference_scalar(py_get(fields, "n_samples_fit_"), context)
    var metric = Int(py=py_get(fields, "_fp_metric"))
    var width = Int(py=py_get(fields, "_fp_width"))
    var n_fit = Int(py=py_get(fields, "n_samples_fit_"))
    var index = py_get(fields, "_fp_index")
    # the fitted rows are this fit's own Array; a replaced attribute is
    # refused before its address is read
    classical_admit_value(index, context)
    if not classical_is_array(index, context):
        raise Error("TypeError: fitted fingerprint rows require native array storage; call fit again")
    var index_address = Int(py=classical_address(index))
    if source is None:
        var own = FpRows(index_address, index_address, n_fit, n_fit, width, metric)
        var triple = _fp_radius_triple(model, binding, own, r, sort, distances, True, radius_family, member_kind,
                                       held, cls_name, context)
        _ = index
        return triple
    var q = fp_input(source, metric, cls_name, "X", context)
    fp_fitted_width_check(cls_name, q.width, width, metric)
    var rows = FpRows(q.buf.addr, index_address, q.rows, n_fit, width, metric)
    var result = _fp_radius_triple(model, binding, rows, r, sort, distances, False, radius_family, member_kind,
                                   held, cls_name, context)
    _ = q^  # keep the admitted query rows and the fitted array alive through the native calls
    _ = index
    return result
