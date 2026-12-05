# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ANN LANE'S CPU (HOST) BINDING (lane/algos-ann): IVF-PQ, t-SNE, CAGRA and the
IVF quantization arms. Every entry takes (addrs, params) lists; the orders
are written in providers/python/x_ann_abi_pyapi.mojo's callers below and in
python/mojolearn/_expansion_ann.py. `bindings/_mojolearn_x_ann_host.mojo`
exports the same names with the same contract on the CPU."""
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_column, entry_numeric_mode, entry_host_vendor, entry_flag
from checks.numerics import GLOBAL_NUMERIC_MODE
from providers.python.x_ann_abi_pyapi_unpack import py_int_list
from x_ann.host.ivf_pq_host import X_ANN_HOST_SABOTAGE
from x_ann.ops_entry_host_fit import (
    ann_ivf_pq_build_host_run, ann_ivf_sq_build_host_run, ann_ivf_rabitq_build_host_run,
    ann_cagra_build_host_run,
)
from x_ann.ops_entry_host import (
    ANN_OPS_HOST_API, ann_ops_host_v1, ann_ivf_pq_search_host_run, ann_ivf_sq_search_host_run,
    ann_ivf_rabitq_search_host_run, ann_cagra_search_host_run, ann_filter_topk_host_run, ann_tsne_fit_host_run,
    ann_refine_host_run, ann_knn_graph_host_run,
)
from core.neighbors_entry_table import NeighborsEntryKey
from core.neighbors_entry_table_ann import ann_ops_publish
from x_ann.tsne_member import tsne_member_publish
from bindings.py_balanced import py_setattr
# TOMBSTONE: `_query_status` (the host refine export's two-span finite status scan; its one caller) deleted
# 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at 58cce46b3a. The same scan runs in
# x_ann/ops_entry_host.mojo `ann_refine_host_run`.


def ivf_pq_build_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """addrs: x, centers, offsets, list_indices, codebooks, codes.
    params: n, dim, n_lists, kmeans_n_iters, seed, pq_dim, pq_bits, pq_kmeans_n_iters.
    UNPACK and PACK only (lane dw-neighbors, 2026-11-21): the body is
    x_ann/ops_entry_host_fit.mojo `ann_ivf_pq_build_host_run`, which the ANN operations table
    (core/neighbors_entry_table_ann.mojo) also calls."""
    # Admit Python addresses while holding the GIL; released work uses native values.
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var n = 0
    with GILReleased(Python()):
        n = ann_ivf_pq_build_host_run(a, p)
    return PythonObject(n)


def ivf_pq_search_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """addrs: centers, offsets, list_indices, codebooks, codes, queries, out_d, out_i, out_n, mask
    (int32 per row, 0 removes the row: the sample filter).
    params: n, dim, n_lists, pq_dim, pq_bits, m, k, n_probes[, status] (status: the host
    address of the int32 word that receives the queries' finite status).
    UNPACK and PACK only: the body is x_ann/ops_entry_host.mojo `ann_ivf_pq_search_host_run`,
    which the ANN operations table (core/neighbors_entry_table_ann.mojo) also
    calls. The export remains for python/mojolearn/_expansion_ann.py."""
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var m = 0
    with GILReleased(Python()):
        m = ann_ivf_pq_search_host_run(a, p)
    return PythonObject(m)


def cagra_build_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """addrs: x, graph_out. params: n, d, intermediate_graph_degree, graph_degree.
    UNPACK and PACK only (lane dw-neighbors, 2026-11-21): the body is
    x_ann/ops_entry_host_fit.mojo `ann_cagra_build_host_run`, which the ANN operations table
    (core/neighbors_entry_table_ann.mojo) also calls."""
    # Admit Python addresses while holding the GIL; released work uses native values.
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var n = 0
    with GILReleased(Python()):
        n = ann_cagra_build_host_run(a, p)
    return PythonObject(n)


def cagra_search_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """addrs: x, graph, queries, out_d, out_i.
    params: n, d, graph_degree, m, k, itopk_size, search_width, max_iterations, n_seeds[, rs[, status]]
    (rs: 0 the evenly spaced seeds, > 0 random_state's, x_ann/cagra_core.mojo cg_seed_node;
    status: the host address of the int32 word that receives the queries' finite status).
    UNPACK and PACK only: the body is x_ann/ops_entry_host.mojo `ann_cagra_search_host_run`,
    which the ANN operations table (core/neighbors_entry_table_ann.mojo) also
    calls. The export remains for python/mojolearn/_expansion_ann.py."""
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var m = 0
    with GILReleased(Python()):
        m = ann_cagra_search_host_run(a, p)
    return PythonObject(m)


def ivf_sq_build_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """addrs: x, centers, offsets, list_indices, vmin, delta, codes.
    params: n, dim, n_lists, kmeans_n_iters, seed[, train_rows_per_list] (release-0845:
    IVFSQIndex max_train_points_per_cluster; 0 or absent keeps the default training rows).
    UNPACK and PACK only (lane dw-neighbors, 2026-11-21): the body is
    x_ann/ops_entry_host_fit.mojo `ann_ivf_sq_build_host_run`, which the ANN operations table
    (core/neighbors_entry_table_ann.mojo) also calls."""
    # Admit Python addresses while holding the GIL; released work uses native values.
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var n = 0
    with GILReleased(Python()):
        n = ann_ivf_sq_build_host_run(a, p)
    return PythonObject(n)


def ivf_sq_search_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """addrs: centers, offsets, list_indices, vmin, delta, codes, mask, queries, out_d, out_i, out_n.
    params: n, dim, n_lists, m, k, n_probes[, status] (the queries' finite status word).
    UNPACK and PACK only: the body is x_ann/ops_entry_host.mojo `ann_ivf_sq_search_host_run`,
    which the ANN operations table (core/neighbors_entry_table_ann.mojo) also
    calls. The export remains for python/mojolearn/_expansion_ann.py."""
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var m = 0
    with GILReleased(Python()):
        m = ann_ivf_sq_search_host_run(a, p)
    return PythonObject(m)


def refine_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """addrs: dataset, queries, candidates (int32 m x k0, < 0 = padding), out_d, out_i.
    params: n, d, m, k0, k[, root[, status]] (root 1: the euclidean metric's square
    roots of the kept distances, lane apple-fast-py2mojo-cluster; status: the
    dataset's and queries' finite status word)."""
    # UNPACK and PACK only (lane typed-core-L8 wave 5): the body, its finite
    # status scan included, is x_ann/ops_entry_host.mojo `ann_refine_host_run`,
    # which the ANN operations table (ANN_OP_REFINE, the public `refine` door)
    # also calls. The export remains for python/mojolearn/_surface_ann.py.
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var m = 0
    with GILReleased(Python()):
        m = ann_refine_host_run(a, p)
    return PythonObject(m)


def knn_graph_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """`mojolearn.knn_graph` on the CPU (lane sc-ann-1): the GPU binding's
    contract (addrs x, out_d, out_i; params n, d, k, method, n_lists,
    n_probes, random_state, root), x_ann/host/knn_graph_host.mojo's body.
    Returns the method run. UNPACK and PACK only (lane typed-core-L8 wave 5):
    the body is x_ann/ops_entry_host.mojo `ann_knn_graph_host_run`, which the
    ANN operations table (ANN_OP_KNN_GRAPH) also calls."""
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var used = 0
    with GILReleased(Python()):
        used = ann_knn_graph_host_run(a, p)
    return PythonObject(used)


def ivf_rabitq_build_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """addrs: x, centers, offsets, list_indices, codes (n x words int32 bit words), norms, ips.
    params: n, dim, n_lists, kmeans_n_iters, seed.
    UNPACK and PACK only (lane dw-neighbors, 2026-11-21): the body is
    x_ann/ops_entry_host_fit.mojo `ann_ivf_rabitq_build_host_run`, which the ANN operations table
    (core/neighbors_entry_table_ann.mojo) also calls."""
    # Admit Python addresses while holding the GIL; released work uses native values.
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var n = 0
    with GILReleased(Python()):
        n = ann_ivf_rabitq_build_host_run(a, p)
    return PythonObject(n)


def ivf_rabitq_search_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """addrs: centers, offsets, list_indices, codes, norms, ips, mask, queries, out_d, out_i, out_n.
    params: n, dim, n_lists, seed, m, k, n_probes[, status] (the queries' finite status word).
    UNPACK and PACK only: the body is x_ann/ops_entry_host.mojo `ann_ivf_rabitq_search_host_run`,
    which the ANN operations table (core/neighbors_entry_table_ann.mojo) also
    calls. The export remains for python/mojolearn/_expansion_ann.py."""
    var a = py_int_list(addrs)
    var p = py_int_list(params)
    var m = 0
    with GILReleased(Python()):
        m = ann_ivf_rabitq_search_host_run(a, p)
    return PythonObject(m)


# TOMBSTONE: x_ann_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by f9b52032a; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_ann.patch


def _publish_ann_ops(module: PythonObject) raises:
    # The CPU column of the ANN operations table
    # (core/neighbors_entry_table_ann.mojo): the ANN search and TSNE owners
    # call this entry with plain values and read the key from the module
    # attribute `x_ann_native_key`. The Python exports remain for
    # python/mojolearn/_expansion_ann.py.
    var api = ANN_OPS_HOST_API.get_or_create_ptr()
    ann_ops_publish(NeighborsEntryKey(Int(GLOBAL_NUMERIC_MODE), 0), Int(api[].entries.unsafe_ptr()),
                    ann_ops_host_v1)
    py_setattr(module, "x_ann_native_key", Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(0)))
    # TSNE's member entry (x_ann/tsne_member.mojo, family 42; lane typed-core-L5, wave 5): its fit runs on this table.
    tsne_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(api[].entries.unsafe_ptr()))


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_ann_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_ann_host() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_ann_host")
        m.def_function[ivf_pq_build_binding]("x_ann_ivf_pq_build")
        m.def_function[ivf_pq_search_binding]("x_ann_ivf_pq_search")
        m.def_function[cagra_build_binding]("x_ann_cagra_build")
        m.def_function[cagra_search_binding]("x_ann_cagra_search")
        m.def_function[ivf_sq_build_binding]("x_ann_ivf_sq_build")
        m.def_function[ivf_sq_search_binding]("x_ann_ivf_sq_search")
        m.def_function[refine_binding]("x_ann_refine")
        m.def_function[knn_graph_binding]("x_ann_knn_graph")
        # TOMBSTONE: x_ann_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by f9b52032a; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_ann.patch
        m.def_function[ivf_rabitq_build_binding]("x_ann_ivf_rabitq_build")
        m.def_function[ivf_rabitq_search_binding]("x_ann_ivf_rabitq_search")
        m.def_function[entry_numeric_mode]("x_ann_numeric_mode")
        m.def_function[entry_host_vendor]("x_ann_vendor")
        m.def_function[entry_numeric_mode]("x_ann_host_numeric_mode")
        m.def_function[entry_host_vendor]("x_ann_host_vendor")
        m.def_function[entry_host_column]("x_ann_host_column")
        m.def_function[entry_flag[X_ANN_HOST_SABOTAGE]]("x_ann_host_sabotage")
        var published_module = m.finalize()
        _publish_ann_ops(published_module)
        return published_module
    except e:
        abort(String("failed to create _mojolearn_x_ann_host: ", e))
