# SPDX-License-Identifier: Apache-2.0
# One native call per public method (lane native-neighbors-20261024): PageRank,
# Louvain, connected_components and SVGP public methods
# (python/mojolearn/_expansion_neighbors.py).
# Each `family_xn_graph_*` operation validates, prepares, runs the family's
# compiled kernels and returns, with the former Python method's refusals,
# operations and order, so the bits do not move.
#
# The shell hands over the x_neighbors binding `_bind` resolved (args[0]; for
# connected_components the one `_backend.binding` resolves for its
# numeric_mode). Every kernel call is `binding.xn_<op>(addresses, ints,
# floats)` exactly as `_XNeighbors._op` made it, with the same buffers, the
# same integers and the same float32-rounded scalars, in the same order. The
# graph inputs are read as before: an `(indptr, indices, n)` tuple or a
# scipy.sparse matrix read natively from its stored buffers (no `tocsr()`), a
# dense matrix as float32. Outputs are new mojolearn Arrays (the Python
# shells' `empty` / `_empty_out`, zero-filled: every element is written by
# the kernel). MOJOLEARN_XN_LAZY_OUT (an opt-in memory-map A/B arm for
# outputs of 64 MB or more, same zeros and the same bits) is not consulted.
from bindings.function_scope_door import FunctionScope, ScopeBlock
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit_arguments
from std.python import Python, PythonObject
from bindings.graph_record_type_unpack import GRAPH_RECORD_TYPE
from bindings.admitted_family_door import admit_family
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_fields, py_setitem
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_unpack import family_isinstance, family_str
from bindings.family_common_pack import family_call, family_call_kw, family_array
from bindings.admitted_input_unpack import admit_typed, classical_view
from bindings.classical_arrays_door import classical_kind
from std.memory import unsafe_memcpy
from bindings.cfb_spectral_door import _as_i32
from bindings.host_sparse_native_door import host_sparse_format, _sparse_fields, host_sparse_dense
from bindings.cfb_sparse_read_unpack import cfb_sparse_triples
from bindings.neighbors_ann_native_door import ann_keep_array
from bindings.mcls_cluster_door import mcls_cluster_operation
from bindings.operation_names_mcls import MCLS_OPN_FAMILY_MCLS_R2
from neighbors.neighbors_graph_run import (
    xn_rows_match_check, xn_graph_square_check, xn_graph_triples_check, xn_graph_weights_check,
    xn_graph_merge_triples, xn_graph_merged_copy, xn_graph_dense_counts, xn_graph_dense_fill, xn_graph_csr_check,
    xn_unit_length_check, xn_unit_missing, xn_pagerank_converged_check, xn_svgp_zero_denominator, xn_svgp_gamma,
    xn_svgp_definite_check,
)
from providers.python.estimator_binding_pyapi_door import estimator_binding, estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import function_device_default
from providers.python.family_public_lifecycle_pyapi_door import family_lifecycle_begin, family_lifecycle_finish
from providers.python.family_public_lifecycle_run import family_lifecycle_spec
from providers.python.neighbors_public_lifecycle_pyapi_door import neighbors_public_end, neighbors_public_refusal
from bindings.py_optional import py_or_none, py_present
from bindings.cluster_keys_unpack import cluster_keys
from std.python._cpython import GILReleased
from bindings.lof_provider_unpack import LofConnection
from neighbors.svgp_run import (
    SVGP_VARIANCE_NONE, SVGP_VARIANCE_LATENT, SVGP_VARIANCE_NOISY, SvgpFitRequest, SvgpQueryRequest, svgp_fit_run,
    svgp_query_run,
)
from neighbors.graph_fit_run import (
    XN_CAPABILITY_UNIT, PageRankRequest, ComponentsRequest, LouvainRequest, LouvainOutcome, xn_capabilities_run,
    pagerank_fit_run, components_run, louvain_fit_run, LeidenRequest, LeidenOutcome, leiden_fit_run,
    SnnRequest, SnnOutcome, snn_run, PagaRequest, PagaOutcome, paga_run, size_relabel_run, GroupCsr,
    paga_group_csr, PhenographRequest, PhenographOutcome, phenograph_run,
)
from neighbors.neighbors_graph_run import (
    xn_leiden_quality, xn_leiden_kl_check, xn_leiden_iterations_check, xn_snn_prune_check, xn_snn_shape_check, xn_paga_size_check,
    xn_label_order, XN_PH_LOUVAIN, xn_ph_algo, xn_ph_metric_check, xn_ph_nn_method_check, xn_ph_k_check,
    xn_ph_min_size_check,
)
from providers.python.family_public_lifecycle_run import FamilyLifecycle
from core.admitted_refusals import admitted_finite_refuse

# Each operation is UNPACK (this file: Python reads, admission, the published
# arrays), RUN (neighbors/graph_fit_run.mojo, neighbors/svgp_run.mojo: typed
# requests on the image's native descriptor entry, no Python object, the GIL
# released once) and PACK (this file: publication). The typed checks, the
# operation requests and the info-word decoding are
# neighbors/neighbors_graph_run.mojo's.


# ---------------------------------------------------------------- glue


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _truth(value: PythonObject) raises -> Bool:
    """`bool(value)`."""
    return Bool(py=family_call(_b().bool, value))


def _eq(a: PythonObject, b: PythonObject) raises -> Bool:
    """`bool(a == b)`."""
    return _truth(family_call(native_loaded_module("operator").eq, a, b))


def _ne(a: PythonObject, b: PythonObject) raises -> Bool:
    """`bool(a != b)`."""
    return _truth(family_call(native_loaded_module("operator").ne, a, b))


def _int(value: PythonObject) raises -> PythonObject:
    """`int(value)`."""
    return family_call(_b().int, value)


def _float(value: PythonObject) raises -> Float64:
    """`float(value)`."""
    return Float64(py=family_call(_b().float, value))


def _attr(model: PythonObject, name: String) raises -> PythonObject:
    """`model.<name>` of a stored attribute, refused as Python refused it."""
    var fields = py_fields(model)
    if not py_contains(fields, PythonObject(name)):
        raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute '" + name + "'")
    return fields[PythonObject(name)]


def _label_order(model: PythonObject, fields: PythonObject) raises -> Bool:
    """`label_order == "size"` of a Louvain / Leiden fit (`xn_label_order`), read once from the instance
    dictionary the fit already holds under the interned key (lane perf-fix-12a, perf-audit-11 A7: it was `_attr`,
    which fetched `__dict__` again and built the key twice). A missing attribute is refused as `_attr` refused
    it; the membership test runs only when the read returns None."""
    var nk = cluster_keys()
    var value = py_get(fields, nk[].k_label_order)
    if value is None and not py_contains(fields, nk[].k_label_order):
        raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute 'label_order'")
    return xn_label_order(family_str(value))


def _held(model: PythonObject, fields: PythonObject, name: String) raises -> PythonObject:
    """`model.<name>` read from the instance dictionary the caller already holds (`_attr` without fetching
    `__dict__` again; merge-release-1). A missing attribute is refused as `_attr` refused it; the membership
    test runs only when the read returns None."""
    var key = PythonObject(name)
    var value = py_get(fields, key)
    if value is None and not py_contains(fields, key):
        raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute '" + name + "'")
    return value


def _addr(array: PythonObject) raises -> Int:
    return Int(py=classical_address(array))


def _float_of(model: PythonObject, name: String) raises -> Float64:
    """`float(model.<name>)`."""
    return _float(_attr(model, name))


def _adjacency(source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_expansion_neighbors._adjacency`: float32 (`_f32(A, "adjacency")`),
    then the square refusal."""
    var a = admit_family(source, 2, "adjacency", context, dense=True).array
    xn_graph_square_check(Int(py=a.shape[0]), Int(py=a.shape[1]))
    return a


struct _Csr(Movable):
    """`_csr_of` / `_csr_graph_of`'s answer: the int32 lists, the float32
    weights (None for an (indptr, indices, n) tuple or for `_csr_of`) and
    n; `present` False for a dense input."""
    var present: Bool
    var indptr: PythonObject
    var indices: PythonObject
    var vals: PythonObject
    var n: Int

    def __init__(out self, present: Bool, indptr: PythonObject, indices: PythonObject, vals: PythonObject, n: Int):
        self.present = present
        self.indptr = indptr
        self.indices = indices
        self.vals = vals
        self.n = n


def _csr_of_triples(triples: PythonObject, n: Int, graph: Bool, context: PythonObject) raises -> PythonObject:
    """`(indptr, indices, data)` of the square `n` x `n` matrix whose
    stored `(row, col, data, shape)` triples are given, as SciPy's
    `tocsr()` builds it: the entries grouped by row in ascending column and
    repeated (row, col) entries merged, their weights summed in stored order
    (core/sparse_coo_csr_impl.mojo `sparse_coo_to_csr_summed`, parallel);
    `data` is None unless `graph`."""
    var rows = _as_i32(triples[0], "rows", context)
    var cols = _as_i32(triples[1], "cols", context)
    var nnz = Int(py=rows.shape[0])
    xn_graph_triples_check(nnz, Int(py=cols.shape[0]))
    var src_vals = PythonObject(None)
    if graph:
        src_vals = admit_family(triples[2], 1, "data", context).array
        xn_graph_weights_check(Int(py=src_vals.shape[0]), nnz)
    var indptr = family_array(Python.tuple(n + 1), "<i4", context)
    # The merged entries land in native scratch sized for the stored count,
    # then the m that remain are copied into exact-size arrays.
    var merged = xn_graph_merge_triples(n, nnz, _addr(rows), _addr(cols), _addr(src_vals) if graph else 0,
                                        _addr(indptr), graph)
    _ = rows  # keep the Python object alive through the native call above
    _ = cols  # keep the Python object alive through the native call above
    _ = src_vals  # keep the Python object alive through the native call above
    var m = merged.count
    var indices = family_array(Python.tuple(m), "<i4", context)
    var vals = family_array(Python.tuple(m), "<f4", context) if graph else PythonObject(None)
    xn_graph_merged_copy(merged, _addr(indices), _addr(vals) if graph else 0)
    _ = merged^  # keep the scratch alive through the copies above
    return Python.tuple(indptr, indices, vals)


def _csr_of_dense(dense: PythonObject, n: Int, graph: Bool, context: PythonObject) raises -> PythonObject:
    """`(indptr, indices, data)` of the nonzero entries of a natively
    densified square float32 adjacency (a BSR / DIA / DOK / LIL container,
    `host_sparse_dense`, which sums duplicates as `tocsr()` does), row by
    row in ascending column (core/sparse_coo_csr_impl.mojo, parallel);
    `data` is None unless `graph`."""
    var indptr = family_array(Python.tuple(n + 1), "<i4", context)
    var address = _addr(dense)
    var m = xn_graph_dense_counts(n, address, _addr(indptr))
    var indices = family_array(Python.tuple(m), "<i4", context)
    var vals = family_array(Python.tuple(m), "<f4", context) if graph else PythonObject(None)
    xn_graph_dense_fill(n, address, _addr(indptr), _addr(indices), _addr(vals) if graph else 0, m)
    _ = dense  # keep the Python object alive through the native calls above
    return Python.tuple(indptr, indices, vals)


def _duck_attr(source: PythonObject, name: String) raises -> PythonObject:
    """`getattr(source, name, None)`: one CPython attribute read (no method
    of the object is called)."""
    return py_call(_b().getattr, source, PythonObject(name), PythonObject(None))


def _duck_array(value: PythonObject, context: PythonObject) raises -> Bool:
    """Whether `value` is exactly a NumPy ndarray or a mojolearn Array."""
    if value is None:
        return False
    var cls = py_type(value)
    var ndarray = py_get(context, "ndarray")
    var array_class = py_get(context, "array_class")
    return (ndarray is not None and cls is ndarray) or (array_class is not None and cls is array_class)


def _duck_kind(source: PythonObject, context: PythonObject) raises -> Int:
    """1 when `source` (not a SciPy container) exposes `shape` and an
    `indptr` array (CSR), 2 when it exposes `shape` and `row` and `col`
    arrays (COO), else 0 (a dense input). Attribute reads only; the arrays
    must be exact NumPy ndarrays or mojolearn Arrays."""
    if _duck_array(source, context) or _duck_attr(source, "shape") is None:
        return 0
    if _duck_array(_duck_attr(source, "indptr"), context):
        return 1
    if _duck_array(_duck_attr(source, "row"), context) and _duck_array(_duck_attr(source, "col"), context):
        return 2
    return 0


def _csr_lists(source: PythonObject, graph: Bool, context: PythonObject) raises -> _Csr:
    """`_csr_of(A)` (graph False) or `_csr_graph_of(A)` (graph True): a
    tuple `(indptr, indices, n)`, an exact SciPy sparse matrix of any format
    read from its stored buffers (CSR as stored; CSC / COO grouped by row
    with duplicates summed, `_csr_of_triples`; BSR / DIA / DOK / LIL
    densified natively, `_csr_of_dense`), or any other object exposing
    `shape` with CSR (`indptr`, `indices`, `data`) or COO (`row`, `col`,
    `data`) arrays, read as attributes; the lists as int32 (`as_i32_c`), the
    weights as float32 (`as_f32_c(M.data, ndim=1, name="data")`). No method
    of the input (`tocsr()`) is called (P1, audit A #3)."""
    var b = _b()
    var indptr = PythonObject(None)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var indices = Optional[PythonObject]()
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var vals = Optional[PythonObject]()
    var n = 0
    # An exact SciPy CSR container is read from its own stored buffers
    # (the instance dictionary, bindings/host_sparse_native_door.mojo
    # _sparse_fields): its `tocsr()` returns itself and `shape` is the
    # stored `_shape`, so the same arrays reach the kernels without running
    # SciPy's Python methods inside the native call. A CSC or COO container
    # is grouped by row natively from its stored triples; BSR / DIA / DOK /
    # LIL are densified natively from their stored buffers.
    var stored_csr = False
    var format = host_sparse_format(source)
    if format == "csr":
        var fields = _sparse_fields(source)
        var stored_shape = py_get(fields, "_shape")
        if (stored_shape is not None and py_type(stored_shape) is b.tuple and len(stored_shape) == 2
                and py_contains(fields, PythonObject("indptr")) and py_contains(fields, PythonObject("indices"))
                and py_contains(fields, PythonObject("data"))):
            if _ne(stored_shape[0], stored_shape[1]):
                raise Error("the adjacency matrix must be square")
            stored_csr = True
            indptr = fields["indptr"]
            indices = py_present(fields["indices"])
            n = Int(py=_int(stored_shape[0]))
            if graph:
                vals = admit_family(fields["data"], 1, "data", context).array
    if stored_csr:
        pass
    elif family_isinstance(source, b.tuple) and Int(py=family_call(b.len, source)) == 3:
        indptr = source[0]
        indices = py_present(source[1])
        n = Int(py=_int(source[2]))
    elif format.byte_length() > 0:
        # TOMBSTONE: P1_NEIGHBORS_GRAPH_TOCSR (removed: the caller's own tocsr(), SciPy Python code, inside the native graph call) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
        # Restore: experiments/removed/P1_NEIGHBORS_GRAPH_TOCSR.patch.
        # i2 correction: CSC / COO duplicates are summed as `tocsr()` summed
        # them, and BSR / DIA / DOK / LIL (or a CSR / CSC / COO whose stored
        # buffers are not well formed) are converted natively, not refused:
        # `host_sparse_dense` (the path spectral takes for them) sums
        # duplicates from the stored buffers, then the nonzeros by row.
        var triples = cfb_sparse_triples(source, context)
        var grouped: PythonObject
        if triples is not None:
            var shape = triples[3]
            if _ne(shape[0], shape[1]):
                raise Error("the adjacency matrix must be square")
            n = Int(py=_int(shape[0]))
            grouped = _csr_of_triples(triples, n, graph, context)
        else:
            var dense = host_sparse_dense(source, format, context)
            var shape = dense.shape
            if _ne(shape[0], shape[1]):
                raise Error("the adjacency matrix must be square")
            n = Int(py=_int(shape[0]))
            grouped = _csr_of_dense(dense, n, graph, context)
        indptr = grouped[0]
        indices = py_present(grouped[1])
        vals = py_present(grouped[2])
    elif _duck_kind(source, context) != 0:
        # i2 correction: a sparse object that is not a SciPy container (it
        # used to reach its own `tocsr()`) is read from its CSR or COO arrays
        # by attribute; a COO is grouped by row with duplicates summed.
        var shape = _duck_attr(source, "shape")
        if (py_type(shape) is not b.tuple or len(shape) != 2 or py_type(shape[0]) is not b.int
                or py_type(shape[1]) is not b.int):
            raise Error("TypeError: a sparse adjacency's shape must be a tuple of two ints")
        if _ne(shape[0], shape[1]):
            raise Error("the adjacency matrix must be square")
        n = Int(py=_int(shape[0]))
        if _duck_kind(source, context) == 1:
            indptr = _duck_attr(source, "indptr")
            indices = py_present(_duck_attr(source, "indices"))
            if not indices:
                raise Error("TypeError: a CSR adjacency must expose indptr, indices and data arrays")
            if graph:
                var data = _duck_attr(source, "data")
                if data is None:
                    raise Error("TypeError: a CSR adjacency must expose indptr, indices and data arrays")
                vals = admit_family(data, 1, "data", context).array
        else:
            var data = _duck_attr(source, "data") if graph else PythonObject(None)
            if graph and data is None:
                raise Error("TypeError: a COO adjacency must expose row, col and data arrays")
            var grouped = _csr_of_triples(Python.tuple(_duck_attr(source, "row"), _duck_attr(source, "col"), data,
                                                       shape), n, graph, context)
            indptr = grouped[0]
            indices = py_present(grouped[1])
            vals = py_present(grouped[2])
    else:
        return _Csr(False, PythonObject(None), PythonObject(None), PythonObject(None), 0)
    var ip = _as_i32(indptr, "indptr", context)
    var ix = _as_i32(py_or_none(indices), "indices", context)
    var indptr_count = Int(py=ip.shape[0])
    # indptr[n] is read only once indptr holds n + 1 entries.
    xn_graph_csr_check(indptr_count, n, graph, _addr(ip) if indptr_count == n + 1 and graph else 0,
                       Int(py=ix.shape[0]) if graph else 0,
                       Int(py=vals.value().shape[0]) if graph and Bool(vals) else -1)
    _ = ip  # keep the Python object alive through the read above
    return _Csr(True, ip, ix, py_or_none(vals), n)


# ---------------------------------------------------------------- PageRank
#
# Door split (lane dw-neighbors-b, 2026-11-21) of PageRank, Louvain and
# connected_components: UNPACK reads the fields, admits the adjacency and
# the caller's vectors and allocates the published array; RUN is
# neighbors/graph_fit_run.mojo (no Python object; one GIL release around
# it); PACK publishes. The image is reached through its native descriptor
# entry, never through a Python export.


def _unit_admit(connection: LofConnection, v: PythonObject, n: Int, what: String,
                context: PythonObject) raises -> PythonObject:
    """UNPACK of `PageRank._unit(v, n, what)`: the image must carry the
    `unit_ff` operation; the caller's vector as float32, of length n."""
    if (xn_capabilities_run(connection.driver) & XN_CAPABILITY_UNIT) == 0:
        xn_unit_missing(what)
    var wv = admit_family(v, 1, what, context).array
    xn_unit_length_check(Int(py=wv.shape[0]), n, what)
    return wv


def _pagerank_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`PageRank.fit(A)`."""
    # UNPACK
    classical_connect_numpy(context)
    var b = _b()
    var binding = args[0]
    var fields = py_fields(model)
    var weight = _attr(model, "weight")
    var binary = weight is None or (py_type(weight) is b.bool and not Bool(py=weight))
    var csr = _csr_lists(args[1], True, context)
    var a = PythonObject(None)
    var n: Int
    if csr.present:
        n = csr.n
    else:
        a = _adjacency(args[1], context)
        n = Int(py=a.shape[0])
    # `n * float(tol)`: its IEEE words are RUN's (xn_pagerank_threshold).
    var tol = _float_of(model, "tol")
    var personalization = _attr(model, "personalization")
    var dangling = _attr(model, "dangling")
    var nstart = _attr(model, "nstart")
    var connection = LofConnection(binding)
    var p = PythonObject(None)
    var dw = PythonObject(None)
    var start = PythonObject(None)
    if personalization is not None:
        p = _unit_admit(connection, personalization, n, "personalization", context)
    if dangling is not None:
        dw = _unit_admit(connection, dangling, n, "dangling", context)
    if nstart is not None:
        start = _unit_admit(connection, nstart, n, "nstart", context)
    var max_iter = Int(py=_int(_attr(model, "max_iter")))
    var alpha = _float_of(model, "alpha")
    var x = family_array(Python.tuple(n), "<f4", context)
    var has_vals = csr.present and csr.vals is not None
    var request = PageRankRequest(csr.present, _addr(csr.indptr) if csr.present else 0,
                                  _addr(csr.indices) if csr.present else 0, _addr(csr.vals) if has_vals else 0,
                                  Int(py=csr.indices.shape[0]) if csr.present else 0,
                                  0 if csr.present else _addr(a), _addr(x), n,
                                  0 if p is None else _addr(p), 0 if dw is None else _addr(dw),
                                  0 if start is None else _addr(start), max_iter, tol, binary, alpha)
    var got = (0, False)
    # RUN
    with GILReleased(Python()):
        got = pagerank_fit_run(connection.driver, request)
    _ = csr^  # keep the admitted lists alive through the native call above
    _ = a  # keep the Python object alive through the native call above
    _ = p  # keep the Python object alive through the native call above
    _ = dw  # keep the Python object alive through the native call above
    _ = start  # keep the Python object alive through the native call above
    _ = x  # keep the Python object alive through the native call above
    # PACK
    if got[1]:
        py_setitem(fields, "pagerank_", x)
        py_setitem(fields, "n_iter_", PythonObject(got[0]))
        return
    xn_pagerank_converged_check(got[1], family_str(_attr(model, "max_iter")))


# ---------------------------------------------------------------- connected components


def _connected_components(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`connected_components(A, directed, connection, return_labels,
    numeric_mode)`: args = (binding, A, directed, connection,
    return_labels)."""
    # UNPACK
    classical_connect_numpy(context)
    var binding = args[0]
    var connection = args[3]
    if _truth(args[2]) and _eq(connection, PythonObject("strong")):
        raise Error("NotImplementedError: connected_components: connection='strong' is not implemented")
    if not py_contains(Python.tuple(PythonObject("weak"), PythonObject("strong")), connection):
        raise Error("connection must be 'weak' or 'strong'")
    var csr = _csr_lists(args[1], False, context)
    var a = PythonObject(None)
    var n: Int
    if csr.present:
        n = csr.n
    else:
        a = _adjacency(args[1], context)
        n = Int(py=a.shape[0])
    var labels = family_array(Python.tuple(max(n, 0)), "<i4", context)
    # Lane gd-resident-2: inside `resident()` the GPU image reads the dense
    # adjacency from its own store in place (found, or put once per scope);
    # outside a scope one atomic load and the block stays empty (address 0).
    var block = ScopeBlock()
    if not csr.present and n > 0:
        var scope = FunctionScope(context)
        if scope.active():
            block.keep(0, scope, args[1], a, n * n)
    var request = ComponentsRequest(csr.present, _addr(csr.indptr) if csr.present else 0,
                                    _addr(csr.indices) if csr.present else 0,
                                    Int(py=csr.indices.shape[0]) if csr.present else 0,
                                    0 if csr.present else _addr(a), _addr(labels), n, block.address())
    var image = LofConnection(binding)
    var components = 0
    # RUN
    try:
        with GILReleased(Python()):
            components = components_run(image.driver, request)
    finally:
        block.settle()  # drop a pin the image's scope cache did not keep
    _ = csr^  # keep the admitted lists alive through the native call above
    _ = a  # keep the Python object alive through the native call above
    _ = labels  # keep the Python object alive through the native call above
    # PACK
    if _truth(args[4]):
        return Python.tuple(PythonObject(components), labels)
    return PythonObject(components)


# ---------------------------------------------------------------- Louvain


def _louvain_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`Louvain.fit(A)`."""
    # UNPACK
    classical_connect_numpy(context)
    var binding = args[0]
    var fields = py_fields(model)
    var max_level = _attr(model, "max_level")
    var ml = PythonObject(0) if max_level is None else _int(max_level)
    if max_level is not None and _truth(family_call(native_loaded_module("operator").lt, ml, PythonObject(1))):
        raise Error("max_level must be a positive integer or None")
    var csr = _csr_lists(args[1], True, context)
    var a = PythonObject(None)
    var n: Int
    if csr.present:
        n = csr.n
    else:
        a = _adjacency(args[1], context)
        n = Int(py=a.shape[0])
    var resolution = _float_of(model, "resolution")
    var threshold = _float_of(model, "threshold")
    var by_size = _label_order(model, fields)
    # `_p2m_relabel`'s answer: one word for an empty graph, as before.
    var labels = family_array(Python.tuple(max(n, 1)), "<i4", context)
    var has_vals = csr.present and csr.vals is not None
    var request = LouvainRequest(csr.present, _addr(csr.indptr) if csr.present else 0,
                                 _addr(csr.indices) if csr.present else 0, _addr(csr.vals) if has_vals else 0,
                                 Int(py=csr.indices.shape[0]) if csr.present else 0,
                                 0 if csr.present else _addr(a), _addr(labels), n, Int(py=ml), resolution,
                                 threshold)
    var connection = LofConnection(binding)
    var outcome = LouvainOutcome()
    # RUN
    with GILReleased(Python()):
        outcome = louvain_fit_run(connection.driver, request)
        if by_size:
            size_relabel_run(connection.driver, request.labels, n, outcome.communities)
    _ = csr^  # keep the admitted lists alive through the native call above
    _ = a  # keep the Python object alive through the native call above
    _ = labels  # keep the Python object alive through the native call above
    # PACK
    py_setitem(fields, "n_communities_", PythonObject(outcome.communities))
    py_setitem(fields, "labels_", labels)
    py_setitem(fields, "modularity_", PythonObject(outcome.modularity))
    py_setitem(fields, "n_levels_", _int(PythonObject(outcome.levels)))


# ---------------------------------------------------------------- Leiden


def _leiden_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`Leiden.fit(A)`: UNPACK reads the fields and admits the adjacency
    (Louvain's forms), RUN is neighbors/graph_fit_run.mojo
    `leiden_fit_run` under one GIL release, PACK publishes."""
    # UNPACK
    classical_connect_numpy(context)
    var binding = args[0]
    var fields = py_fields(model)
    var n_iterations = xn_leiden_iterations_check(Int(py=_int(_attr(model, "n_iterations"))))
    var quality = xn_leiden_quality(family_str(_attr(model, "objective_function")))
    var random_state = _attr(model, "random_state")
    var seed = 0 if random_state is None else Int(py=_int(random_state))
    var csr = _csr_lists(args[1], True, context)
    var a = PythonObject(None)
    var n: Int
    if csr.present:
        n = csr.n
    else:
        a = _adjacency(args[1], context)
        n = Int(py=a.shape[0])
    # lane ref-gaps-3: resolution=None is leidenalg's "not passed" (Scanpy and phenograph pass it only when not
    # None), whose default resolution_parameter is 1.0; Significance and Surprise take only None or 1.
    # merge-release-1: resolution, directed and use_weights are read from the fields this fit already holds
    # (`_held`), label_order under its interned key (`_label_order`, perf-fix-12a A7): no second __dict__ fetch.
    var resolution_obj = _held(model, fields, "resolution")
    var resolution = 1.0 if resolution_obj is None else _float(resolution_obj)
    var by_size = _label_order(model, fields)
    # lane sc-cyto-2 (2026-11-29): Scanpy's `directed` and `use_weights`, read once per fit. The graph is
    # symmetric (refused otherwise), where the directed and undirected qualities are one function, so `directed`
    # is admitted, not routed. use_weights=False clusters every stored edge at weight 1: the CSR forms drop
    # their weights; a dense adjacency becomes its unweighted CSR (native, parallel), only for these callers.
    var directed = _held(model, fields, "directed")
    if directed is not None and py_type(directed) is not _b().bool:
        raise Error("ValueError: Leiden: directed must be None, True or False")
    var use_weights = _truth(_held(model, fields, "use_weights"))
    xn_leiden_kl_check(quality, resolution_obj is not None, resolution,
                       use_weights and (not csr.present or csr.vals is not None), "resolution", "Leiden")
    if not use_weights and not csr.present:
        var lists = _csr_of_dense(a, n, False, context)
        csr = _Csr(True, lists[0], lists[1], PythonObject(None), n)
        a = PythonObject(None)
    var labels = family_array(Python.tuple(max(n, 1)), "<i4", context)
    var has_vals = csr.present and csr.vals is not None and use_weights
    var request = LeidenRequest(csr.present, _addr(csr.indptr) if csr.present else 0,
                                _addr(csr.indices) if csr.present else 0, _addr(csr.vals) if has_vals else 0,
                                Int(py=csr.indices.shape[0]) if csr.present else 0,
                                0 if csr.present else _addr(a), _addr(labels), n, n_iterations, quality, seed,
                                resolution)
    var connection = LofConnection(binding)
    var outcome = LeidenOutcome()
    # RUN
    with GILReleased(Python()):
        outcome = leiden_fit_run(connection.driver, request)
        if by_size:
            size_relabel_run(connection.driver, request.labels, n, outcome.communities)
    _ = csr^  # keep the admitted lists alive through the native call above
    _ = a  # keep the Python object alive through the native call above
    _ = labels  # keep the Python object alive through the native call above
    # PACK
    py_setitem(fields, "n_communities_", PythonObject(outcome.communities))
    py_setitem(fields, "labels_", labels)
    py_setitem(fields, "quality_", PythonObject(outcome.quality))
    py_setitem(fields, "n_iterations_", _int(PythonObject(outcome.iterations)))


# ---------------------------------------------------------------- shared-nearest-neighbor graph


# The record type's struct and slot live in bindings/graph_record_type_unpack.mojo (same slot name and layout), which
# the graph lifecycle's exact-type admission reads too (history-audit-6).
def _graph_record_type() raises -> PythonObject:
    """`types.SimpleNamespace`: one slot fetch and one flag test per call (lane sc-kernels-fix-1; before, every
    CSR result imported `types` and read the attribute again). `ready` is set last, so a resolve that raised is
    run again whole by the next call."""
    var slot = GRAPH_RECORD_TYPE.get_or_create_ptr()
    if not slot[].ready:
        # `builtins.__import__` (a C function) returns the `types` module from sys.modules when it is there and
        # imports it otherwise: the same object the former sys.modules read gave, through the builtins this door
        # already admits (no `sys` admission of its own, tools/check_admitted_call.py).
        var types = family_call(_b().__import__, PythonObject("types"))
        slot[].record = family_call(_b().getattr, types, PythonObject("SimpleNamespace"))
        slot[].ready = True
    return slot[].record


def csr_graph_record(data: PythonObject, indices: PythonObject, indptr: PythonObject,
                     n_rows: Int, n_cols: Int) raises -> PythonObject:
    """PACK of a CSR result (lane sc-graph-1; Andrew 2026-11-28: no SciPy):
    a `types.SimpleNamespace` (a C type: no Python code runs) holding the
    three finished arrays, `shape` and `format = "csr"`. Every graph entry
    of this package reads it back (the CSR duck form of `_csr_lists`,
    DiffusionMap's door), and SciPy users can wrap the same three arrays."""
    var keywords = Python.dict()
    py_setitem(keywords, "indptr", indptr)
    py_setitem(keywords, "indices", indices)
    py_setitem(keywords, "data", data)
    py_setitem(keywords, "shape", Python.tuple(n_rows, n_cols))
    py_setitem(keywords, "format", PythonObject("csr"))
    return family_call_kw(_graph_record_type(), keywords)


def _snn(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`shared_neighbors_graph(knn, prune_snn, numeric_mode, device)`: args
    = (binding, knn, prune_snn, device). UNPACK admits the neighbor lists
    (an (n, k) integer index array, a SciPy sparse kNN graph or an
    (indptr, indices, n) tuple: each row's stored columns are its
    neighbors), RUN is neighbors/graph_fit_run.mojo `snn_run` under one GIL
    release, PACK publishes the three finished buffers as a CSR record."""
    # UNPACK
    classical_connect_numpy(context)
    var binding = args[0]
    var prune = _float(args[2])
    xn_snn_prune_check(prune)
    var csr = _csr_lists(args[1], False, context)
    var idx = PythonObject(None)
    var n: Int
    var nnz: Int
    var k = 0
    if csr.present:
        n = csr.n
        nnz = Int(py=csr.indices.shape[0])
    else:
        var view = classical_view(args[1], context, "knn")
        var kind = classical_kind(view, context)
        if kind != "i" and kind != "u":
            raise Error("TypeError: shared_neighbors_graph: knn must be an (n, k) array of integer neighbor "
                        "indices or a sparse kNN graph, got an array of kind '" + kind + "'")
        idx = admit_typed(view, "<i4", 2, "knn", context).keep
        n = Int(py=idx.shape[0])
        k = Int(py=idx.shape[1])
        xn_snn_shape_check(n, k)
        nnz = n * k
    var indptr = family_array(Python.tuple(n + 1), "<i4", context)
    var request = SnnRequest(_addr(csr.indptr) if csr.present else 0,
                             _addr(csr.indices) if csr.present else _addr(idx), nnz, k, _addr(indptr), n, prune)
    var connection = LofConnection(binding)
    var outcome = SnnOutcome()
    # RUN
    with GILReleased(Python()):
        outcome = snn_run(connection.driver, request)
    _ = csr^  # keep the admitted lists alive through the native call above
    _ = idx  # keep the Python object alive through the native call above
    # PACK
    var m = outcome.nnz
    var data = family_array(Python.tuple(m), "<f4", context)
    var indices = family_array(Python.tuple(m), "<i4", context)
    if m > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=_addr(data)),
                      src=outcome.data.unsafe_ptr(), count=m)
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=_addr(indices)),
                      src=outcome.indices.unsafe_ptr(), count=m)
    _ = outcome^
    return csr_graph_record(data, indices, indptr, n, n)


# ---------------------------------------------------------------- PAGA


def _group_csr_matrix(csr: GroupCsr, c: Int, context: PythonObject) raises -> PythonObject:
    """PACK of a c x c PAGA result: a CSR record (`csr_graph_record`) over
    three new float32 / int32 arrays copied from the native lists."""
    var m = len(csr.indices)
    var data = family_array(Python.tuple(m), "<f4", context)
    var indices = family_array(Python.tuple(m), "<i4", context)
    var indptr = family_array(Python.tuple(c + 1), "<i4", context)
    unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=_addr(indptr)),
                  src=csr.indptr.unsafe_ptr(), count=c + 1)
    if m > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=_addr(data)),
                      src=csr.data.unsafe_ptr(), count=m)
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=_addr(indices)),
                      src=csr.indices.unsafe_ptr(), count=m)
    return csr_graph_record(data, indices, indptr, c, c)


def _paga_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`PAGA.fit(A, labels)`: UNPACK reads the fields and admits the graph
    (Louvain's forms; every stored edge counts once, in its direction) and
    the int32 labels, RUN is neighbors/graph_fit_run.mojo `paga_run` under
    one GIL release, PACK publishes the c x c arrays."""
    # UNPACK
    classical_connect_numpy(context)
    var binding = args[0]
    var fields = py_fields(model)
    var version = family_str(_attr(model, "model"))
    if version != "v1.2":
        raise Error("ValueError: PAGA: model must be 'v1.2', got '" + version + "'")
    if len(args) < 3 or args[2] is None:
        raise Error("ValueError: PAGA.fit requires the group labels (fit(A, labels))")
    var csr = _csr_lists(args[1], False, context)
    var a = PythonObject(None)
    var n: Int
    if csr.present:
        n = csr.n
    else:
        a = _adjacency(args[1], context)
        n = Int(py=a.shape[0])
    var labels = admit_typed(args[2], "<i4", 1, "labels", context).keep
    xn_paga_size_check(n, Int(py=labels.shape[0]))
    var request = PagaRequest(csr.present, _addr(csr.indptr) if csr.present else 0,
                              _addr(csr.indices) if csr.present else 0,
                              Int(py=csr.indices.shape[0]) if csr.present else 0,
                              0 if csr.present else _addr(a), _addr(labels), n)
    var connection = LofConnection(binding)
    var outcome = PagaOutcome()
    # RUN
    with GILReleased(Python()):
        outcome = paga_run(connection.driver, request)
    _ = csr^  # keep the admitted lists alive through the native call above
    _ = a  # keep the Python object alive through the native call above
    _ = labels  # keep the Python object alive through the native call above
    # PACK
    var c = outcome.groups
    var sizes = family_array(Python.tuple(c), "<i4", context)
    if c > 0:
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=_addr(sizes)),
                      src=outcome.sizes.unsafe_ptr(), count=c)
    py_setitem(fields, "connectivities_", _group_csr_matrix(paga_group_csr(outcome.connectivities, c), c, context))
    py_setitem(fields, "connectivities_tree_", _group_csr_matrix(paga_group_csr(outcome.tree, c), c, context))
    _ = outcome^
    py_setitem(fields, "group_sizes_", sizes)
    py_setitem(fields, "n_groups_", PythonObject(c))


# ---------------------------------------------------------------- PhenoGraph
# (lane sc-cyto-2, 2026-11-29). Its operations are tested after every older
# one in `_neighbors_graph_operation_route`, and its lifecycle is applied
# there (`_phenograph_public`), so no older operation pays a compare for it.


def _ph_partition_name(value: PythonObject) raises -> String:
    """`partition_type`: None (RBConfigurationVertexPartition, phenograph's
    default), a name, or a class (its `__name__`, a type slot read)."""
    if value is None:
        return String("RBConfigurationVertexPartition")
    if py_type(value) is _b().type:
        return family_str(_duck_attr(value, "__name__"))
    return family_str(value)


def _phenograph_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`PhenoGraph.fit(X)`: UNPACK reads the fields and admits the data
    matrix (float32, n x d) or the kNN graph (Louvain's sparse forms: each
    row's stored columns are its neighbors), RUN is neighbors/graph_fit_run.mojo
    `phenograph_run` under one GIL release, PACK publishes the labels, the
    quality and the graph."""
    # UNPACK
    classical_connect_numpy(context)
    var binding = args[0]
    var fields = py_fields(model)
    var algo = xn_ph_algo(family_str(_attr(model, "clustering_algo")))
    if _truth(_attr(model, "directed")):
        raise Error("ValueError: PhenoGraph: directed=True is not supported; Louvain and Leiden cluster the "
                    "symmetrized graph (directed=False)")
    if not _truth(_attr(model, "jaccard")):
        raise Error("ValueError: PhenoGraph: jaccard=False (phenograph's Gaussian kernel weights) is not "
                    "supported; the edge weights are the Jaccard indices of the neighbor lists")
    xn_ph_metric_check(family_str(_attr(model, "primary_metric")))
    xn_ph_nn_method_check(family_str(_attr(model, "nn_method")))
    var prune = _truth(_attr(model, "prune"))
    var min_size = Int(py=_int(_attr(model, "min_cluster_size")))
    xn_ph_min_size_check(min_size)
    var q_tol = _float_of(model, "q_tol")
    if not (q_tol >= 0.0):
        raise Error("ValueError: PhenoGraph: q_tol must be a non-negative number, got " + String(q_tol))
    var resolution = 1.0
    var n_iterations = -1
    var quality = 0
    var seed = 0
    var weighted = True
    if algo != XN_PH_LOUVAIN:
        # lane ref-gaps-3: None is phenograph's "not passed" (cluster.py:123), leidenalg's default 1.0
        var resolution_obj = _attr(model, "resolution_parameter")
        resolution = 1.0 if resolution_obj is None else _float(resolution_obj)
        n_iterations = xn_leiden_iterations_check(Int(py=_int(_attr(model, "n_iterations"))))
        quality = xn_leiden_quality(_ph_partition_name(_attr(model, "partition_type")))
        var random_state = _attr(model, "seed")
        seed = 0 if random_state is None else Int(py=_int(random_state))
        weighted = _truth(_attr(model, "use_weights"))
        xn_leiden_kl_check(quality, resolution_obj is not None, resolution, weighted, "resolution_parameter",
                           "PhenoGraph")
    var csr = _csr_lists(args[1], False, context)
    var x = PythonObject(None)
    var n: Int
    var d = 0
    var k = 0
    var nnz = 0
    if csr.present:
        n = csr.n
        nnz = Int(py=csr.indices.shape[0])
    else:
        x = admit_family(args[1], 2, "X", context, dense=True).array
        n = Int(py=x.shape[0])
        d = Int(py=x.shape[1])
        k = Int(py=_int(_attr(model, "k")))
        xn_ph_k_check(k, n)
    var labels = family_array(Python.tuple(max(n, 1)), "<i4", context)
    var indptr = family_array(Python.tuple(n + 1), "<i4", context)
    var request = PhenographRequest(0 if csr.present else _addr(x), d, k, _addr(csr.indptr) if csr.present else 0,
                                    _addr(csr.indices) if csr.present else 0, nnz, n, _addr(indptr), _addr(labels),
                                    prune, algo, weighted, resolution, q_tol, n_iterations, quality, seed, min_size)
    var connection = LofConnection(binding)
    var outcome = PhenographOutcome()
    # RUN
    with GILReleased(Python()):
        outcome = phenograph_run(connection.driver, request)
    _ = csr^  # keep the admitted lists alive through the native call above
    _ = x  # keep the Python object alive through the native call above
    # PACK
    if outcome.status != 0:
        admitted_finite_refuse(outcome.status, String(py_type(model).__name__))
    var m = outcome.nnz
    var data = family_array(Python.tuple(m), "<f4", context)
    var indices = family_array(Python.tuple(m), "<i4", context)
    if m > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=_addr(data)),
                      src=outcome.data.unsafe_ptr(), count=m)
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=_addr(indices)),
                      src=outcome.indices.unsafe_ptr(), count=m)
    py_setitem(fields, "labels_", labels)
    py_setitem(fields, "n_communities_", PythonObject(outcome.communities))
    py_setitem(fields, "Q_", PythonObject(outcome.quality))
    py_setitem(fields, "n_iterations_", _int(PythonObject(outcome.iterations)))
    py_setitem(fields, "graph_", csr_graph_record(data, indices, indptr, n, n))
    _ = outcome^


def _phenograph_public(model: PythonObject, operation: String, args: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """PhenoGraph's fit / fit_predict inside the graph estimators' lifecycle
    (`neighbors_graph_operation`'s begin, refusal, end and finish, with the
    spec Louvain's fit has: the input passes through to the owner)."""
    var predict = operation == "family_xn_graph_phenograph_fit_predict"
    var lifecycle = FamilyLifecycle("fit_predict" if predict else "fit", replace=False, graph=True)
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        _phenograph_fit(model, call.args, context)
        result = _attr(model, "labels_") if predict else model
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)


# ---------------------------------------------------------------- SVGP
#
# Door split (lane dw-neighbors-b, 2026-11-21): UNPACK reads the fields,
# admits X, y and the caller's inducing points and allocates the published
# arrays; RUN is neighbors/svgp_run.mojo (no Python object; one GIL release
# around it); PACK publishes. The kernel helper (`_k(Q, Z_)`: the rbf kernel,
# then the kernel variance scale) is RUN's, on the estimator's image.


def _svgp_gamma(model: PythonObject) raises -> Float64:
    """`SVGP._gamma_value()`: 1 / (2 * ls * ls) in IEEE double, ls ** 2 as
    one product."""
    var ls = _float(_attr(model, "lengthscale"))
    # The interpreter's minor version picks its own wording for the float
    # division by zero the former `1.0 / (2 * ls * ls)` raised; it is read
    # only on that refusal path, as before the door split.
    var python_minor = 0
    if xn_svgp_zero_denominator(ls):
        python_minor = Int(py=native_loaded_module("sys").version_info[1])
    return xn_svgp_gamma(ls, python_minor)


def _svgp_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`SVGP.fit(X, y)`."""
    # UNPACK
    classical_connect_numpy(context)
    var b = _b()
    var binding = args[0]
    var fields = py_fields(model)
    var x = admit_family(args[1], 2, "X", context, dense=True).array
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var yv = admit_family(args[2], 1, "y", context).array
    xn_rows_match_check(Int(py=yv.shape[0]), n)
    var inducing = _attr(model, "inducing_points")
    var z: PythonObject
    var pick_rows = inducing is None
    if not pick_rows:
        z = ann_keep_array(inducing, admit_family(inducing, 2, "inducing_points", context, dense=True).array, context)
    else:
        var m_obj = family_call(b.min, _int(_attr(model, "n_inducing")), PythonObject(n))
        if _truth(family_call(native_loaded_module("operator").le, m_obj, PythonObject(0))):
            # `as_i32_c` of the empty row list.
            raise Error("mojolearn: rows is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) "
                        + "while a minimum of 1 is required.")
        z = family_array(Python.tuple(Int(py=m_obj), d), "<f4", context)
    var mz = Int(py=z.shape[0])
    var alpha = family_array(Python.tuple(mz), "<f4", context)
    var c = family_array(Python.tuple(mz, mz), "<f4", context)
    var qmu = family_array(Python.tuple(mz), "<f4", context)
    var qsqrt = family_array(Python.tuple(mz, mz), "<f4", context)
    var gamma = _svgp_gamma(model)
    var kernel_variance = _float_of(model, "kernel_variance")
    var noise_variance = _float_of(model, "noise_variance")
    var jitter = _float_of(model, "jitter")
    var request = SvgpFitRequest(_addr(x), _addr(yv), _addr(z), _addr(alpha), _addr(c), _addr(qmu), _addr(qsqrt),
                                 n, mz, d, pick_rows, gamma, kernel_variance, noise_variance, jitter)
    var connection = LofConnection(binding)
    var fitted = (Float64(0.0), False)
    # RUN
    with GILReleased(Python()):
        fitted = svgp_fit_run(connection.driver, request)
    _ = x  # keep the Python object alive through the native call above
    _ = yv  # keep the Python object alive through the native call above
    _ = z  # keep the Python object alive through the native call above
    _ = alpha  # keep the Python object alive through the native call above
    _ = c  # keep the Python object alive through the native call above
    _ = qmu  # keep the Python object alive through the native call above
    _ = qsqrt  # keep the Python object alive through the native call above
    # PACK
    py_setitem(fields, "precision_", PythonObject("float-float"))
    xn_svgp_definite_check(fitted[1])
    py_setitem(fields, "Z_", z)
    py_setitem(fields, "_alpha", alpha)
    py_setitem(fields, "_C", c)
    py_setitem(fields, "q_mu_", qmu)
    py_setitem(fields, "q_sqrt_", qsqrt)
    py_setitem(fields, "elbo_", PythonObject(fitted[0]))
    py_setitem(fields, "n_features_in_", PythonObject(d))


def _svgp_query(model: PythonObject, args: PythonObject, kind: Int,
                context: PythonObject) raises -> PythonObject:
    """The mean (SVGP_VARIANCE_NONE: the variance is computed as `predict_f`
    computed it and dropped), or `(mean, variance)`: the latent function's,
    or with `noise_variance` added (`predict_y`)."""
    # UNPACK
    classical_connect_numpy(context)
    var binding = args[0]
    var q = admit_family(args[1], 2, "X", context, dense=True).array
    var z = _attr(model, "Z_")
    var m = Int(py=z.shape[0])
    var nq = Int(py=q.shape[0])
    var d = Int(py=q.shape[1])
    var old_items = _truth(context["family_svc_xn_old_items"])
    var alpha = _attr(model, "_alpha")
    var c = _attr(model, "_C")
    var gamma = _svgp_gamma(model)
    var kernel_variance = _float_of(model, "kernel_variance")
    var noise_variance = Float64(0.0)
    if kind == SVGP_VARIANCE_NOISY:
        noise_variance = _float_of(model, "noise_variance")
    var mean = family_array(Python.tuple(nq), "<f4", context)
    var variance = PythonObject(None)
    var variance_at = 0
    if kind != SVGP_VARIANCE_NONE:
        variance = family_array(Python.tuple(nq), "<f4", context)
        variance_at = _addr(variance)
    var request = SvgpQueryRequest(_addr(q), _addr(z), _addr(alpha), _addr(c), _addr(mean), variance_at, nq, m, d,
                                   gamma, kernel_variance, noise_variance, kind, old_items)
    var connection = LofConnection(binding)
    # RUN
    with GILReleased(Python()):
        svgp_query_run(connection.driver, request)
    _ = q  # keep the Python object alive through the native call above
    _ = z  # keep the Python object alive through the native call above
    _ = alpha  # keep the Python object alive through the native call above
    _ = c  # keep the Python object alive through the native call above
    _ = mean  # keep the Python object alive through the native call above
    _ = variance  # keep the Python object alive through the native call above
    # PACK
    if kind == SVGP_VARIANCE_NONE:
        return mean
    return Python.tuple(mean, variance)


def _svgp_predict(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`SVGP.predict(X)`: the mean of `predict_f(X)`."""
    return _svgp_query(model, args, SVGP_VARIANCE_NONE, context)


def _svgp_predict_y(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`SVGP.predict_y(X)`: `predict_f`'s mean, and its variance plus
    `noise_variance`."""
    return _svgp_query(model, args, SVGP_VARIANCE_NOISY, context)


def _svgp_predict_f(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`SVGP.predict_f(X)`: (mean, var) of the latent function."""
    return _svgp_query(model, args, SVGP_VARIANCE_LATENT, context)


def _svgp_score(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`RegressorScoreMixin.score(X, y, sample_weight)` as SVGP inherited
    it: y as float32 (`as_f32_c(y, ndim=None, name="y")`), the prediction,
    then `metrics.r2_score(y, pred, sample_weight=..., numeric_mode=...)`
    through the metrics owner; args = (binding, X, y, sample_weight[, the
    metrics binding]). Without a metrics binding the model's numeric_mode
    selects the import-connected one here, as `_get_binding` selected it."""
    classical_connect_numpy(context)
    var truth = admit_family(args[2], -1, "y", context).array
    var prediction = _svgp_predict(model, args, context)
    var mode = py_get(py_fields(model), PythonObject("numeric_mode"), PythonObject(None))
    var metrics = args[4] if len(args) > 4 and args[4] is not None else estimator_binding(
        model, "_mojolearn_metrics", context)
    return mcls_cluster_operation(MCLS_OPN_FAMILY_MCLS_R2, Python.tuple(metrics, truth, prediction, args[3],
                                  PythonObject("uniform_average"), PythonObject(True), mode), context)


# connected_components has a device image (`_mojolearn_x_neighbors` of the GPU
# set) and its CPU identical image connected beside it at import
# (python/mojolearn/_expansion_neighbors.py `connect_bindings`).
comptime _CC_HAS_GPU = True
comptime _CC_HAS_CPU = True


def _neighbors_graph_operation_route(model: PythonObject, operation: String, args: PythonObject,
                                     context: PythonObject) raises -> PythonObject:
    # Dispatch order (lane perf-fix-12a, perf-audit-11 A2): the operations of
    # 0f0842675b first, in their order (connected components, pagerank,
    # louvain, svgp); the single-cell additions (leiden, paga, snn) after
    # them, so an existing operation pays no compare for them. Each branch
    # admits its arguments once (`xn_admit_arguments`, as the shared admission
    # did); connected_components and shared_neighbors_graph first resolve
    # their binding from the call's `device`, as before. An existing operation
    # now makes the same compares as at 0f0842675b or fewer (connected
    # components 1 instead of 5, svgp one fewer: the duplicate connected
    # components test after admission is gone). The second snn test that
    # could never be reached is deleted.
    if operation == "family_xn_graph_connected_components":
        # connected_components(numeric_mode, A, directed, connection,
        # return_labels, device): the family door resolves no binding for it
        # (bindings/native_operation_codes.mojo `family_route`), so the one
        # lookup is here, after the call's `device` (lane vdf-misc) is
        # admitted in the shared words. None (device and mode) is the same
        # estimator_binding_mode(None, ...) call the family door made; a mode
        # word selects its binding as before; an explicit "cpu" beside a GPU
        # set selects the CPU identical module (estimator_binding_device).
        var device = function_device_default()
        if args[5] is not None:
            device = function_device_admit(args[5], "connected_components", _CC_HAS_GPU, _CC_HAS_CPU, context, _b())
        var selected = Python.list(estimator_binding_device(device, args[0], "_mojolearn_x_neighbors", context))
        for i in range(1, len(args)):  # driver-loop: over fixed public function arguments
            _ = py_call(selected.append, args[i])
        return _connected_components(xn_admit_arguments(selected, context), context)
    if operation == "family_xn_graph_pagerank_fit":
        _pagerank_fit(model, xn_admit_arguments(args, context), context)
        return model
    if operation == "family_xn_graph_louvain_fit":
        _louvain_fit(model, xn_admit_arguments(args, context), context)
        return model
    if operation == "family_xn_graph_louvain_fit_predict":
        _louvain_fit(model, xn_admit_arguments(args, context), context)
        return _attr(model, "labels_")
    if operation == "family_xn_graph_svgp_fit":
        _svgp_fit(model, xn_admit_arguments(args, context), context)
        return model
    if operation == "family_xn_graph_svgp_predict":
        return _svgp_predict(model, xn_admit_arguments(args, context), context)
    if operation == "family_xn_graph_svgp_predict_f":
        return _svgp_predict_f(model, xn_admit_arguments(args, context), context)
    if operation == "family_xn_graph_svgp_predict_y":
        return _svgp_predict_y(model, xn_admit_arguments(args, context), context)
    if operation == "family_xn_graph_svgp_score":
        return _svgp_score(model, xn_admit_arguments(args, context), context)
    if operation == "family_xn_graph_leiden_fit":
        _leiden_fit(model, xn_admit_arguments(args, context), context)
        return model
    if operation == "family_xn_graph_leiden_fit_predict":
        _leiden_fit(model, xn_admit_arguments(args, context), context)
        return _attr(model, "labels_")
    if operation == "family_xn_graph_paga_fit":
        _paga_fit(model, xn_admit_arguments(args, context), context)
        return model
    if operation == "family_xn_graph_snn":
        # shared_neighbors_graph(numeric_mode, knn, prune_snn, device): the
        # one binding lookup after the call's `device`, as
        # connected_components makes it (the family door resolves none).
        var snn_device = function_device_default()
        if args[3] is not None:
            snn_device = function_device_admit(args[3], "shared_neighbors_graph", _CC_HAS_GPU, _CC_HAS_CPU, context,
                                               _b())
        var chosen = Python.list(estimator_binding_device(snn_device, args[0], "_mojolearn_x_neighbors", context))
        for i in range(1, len(args)):  # driver-loop: over fixed public function arguments
            _ = py_call(chosen.append, args[i])
        return _snn(xn_admit_arguments(chosen, context), context)
    # lane sc-cyto-2: PhenoGraph, after every older operation and after the
    # single-cell additions above (merge-release-1: perf-fix-12a's order), its
    # arguments admitted once as the shared admission admitted them (its
    # lifecycle is applied here: `family_lifecycle_spec` has no row for it)
    if operation == "family_xn_graph_phenograph_fit" or operation == "family_xn_graph_phenograph_fit_predict":
        return _phenograph_public(model, operation, xn_admit_arguments(args, context), context)
    # an unknown operation: the shared admission ran before this refusal, as before
    _ = xn_admit_arguments(args, context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def neighbors_graph_operation(model: PythonObject, operation: String, args: PythonObject,
                              context: PythonObject) raises -> PythonObject:
    """The public operation: the estimators that formerly took the `_mode`
    class-creation wrappers run their whole lifecycle around the owner
    (providers/python/family_public_lifecycle_pyapi.mojo); every other
    operation goes straight to the owner."""
    var lifecycle = family_lifecycle_spec(operation)
    if lifecycle.method.byte_length() == 0:
        return _neighbors_graph_operation_route(model, operation, args, context)
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        result = _neighbors_graph_operation_route(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)
