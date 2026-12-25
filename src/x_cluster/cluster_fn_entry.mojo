# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER STEP FUNCTIONS' TYPED ENTRY (lane w520-s3a, 2026-12-20): scikit-learn 1.9.1's functions that are one
step of a clustering fit, `sklearn.cluster.kmeans_plusplus`, `estimate_bandwidth`, `get_bin_seeds`,
`cluster_optics_dbscan` and `cluster_optics_xi`, through the generic C function call (table
mojolearn.cluster.functions.v1, routed by cluster/function_rows_cluster.mojo). ONE BODY: each runs the very step its
fit runs (x_cluster/entries.mojo ENTRY_KMEANS_PLUSPLUS .. ENTRY_OPTICS_XI over `greedy_kmeans_pp_indices`,
`estimate_bandwidth_ops`, `ops.bin_seeds`, `optics_dbscan_ops`, `optics_xi_ops`) on this column's ops, through the
column's variants backend (`execute`): the CPU column's host ops, a GPU column's device ops, so the GPU path is GPU
only, as the fits'. No estimator is made.

  op 0 kmeans_plusplus       addresses 0 X (n x d float32), 1 sample_weight (n float32; 0 none); ints 0 n, 1 d,
                             2 n_clusters, 3 random_state, 4 its given flag, 9 n_local_trials (0 None). Fields centers,
                             indices
  op 1 estimate_bandwidth    addresses 0 X; ints 0 n, 1 d, 3 random_state, 4 its given flag, 9 n_samples (0 None);
                             floats 0 quantile. Field bandwidth
  op 2 get_bin_seeds         addresses 0 X; ints 0 n, 1 d, 5 min_bin_freq; floats 1 bin_size. Field bin_seeds
  op 3 cluster_optics_dbscan addresses 0 reachability (n float32), 1 core_distances (n float32), 2 ordering (n int64);
                             ints 0 n; floats 2 eps. Field labels
  op 4 cluster_optics_xi     addresses 0 reachability, 2 ordering, 3 predecessor (n int64); ints 0 n, 6 min_samples'
                             form (0 an int, 1 a fraction), 7 min_cluster_size's form (0 an int, 1 a fraction, 2
                             None), 8 predecessor_correction; floats 3 min_samples, 0 min_cluster_size... see `_op_xi`
  result    the RESULT handle this entry mints (core/result_store.mojo `result_mint`; "entry_result")

CARE: once per call: the arrays read once into the backend's lists, one step on the column (the step's own cells,
parallel inside), the answer minted. The ordering and predecessor words travel as the step's int words (n each, once
per call). State: none.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.fn_words import fn_given, fn_word_int
from core.result_store import ResultArray, result_mint
from x_cluster.out import ClusterOut
from x_cluster.variants_dispatch import KMeansVariantsBackend
from x_cluster.variants_host import VariantsHostBackend
from x_cluster.variants_device import VariantsDeviceBackend
from x_cluster.xcluster_member import _optics_size
from x_cluster.entries import (
    ENTRY_KMEANS_PLUSPLUS, ENTRY_ESTIMATE_BANDWIDTH, ENTRY_BIN_SEEDS, ENTRY_OPTICS_DBSCAN, ENTRY_OPTICS_XI,
)

comptime CLUSTER_FN_ABI = "mojolearn.cluster.functions.v1"
comptime CLUSTER_FN_KMEANS_PLUSPLUS = 0
comptime CLUSTER_FN_ESTIMATE_BANDWIDTH = 1
comptime CLUSTER_FN_GET_BIN_SEEDS = 2
comptime CLUSTER_FN_OPTICS_DBSCAN = 3
comptime CLUSTER_FN_OPTICS_XI = 4
comptime CLUSTER_FN_OPERATION_COUNT = 5
comptime CLUSTER_FN_ADDRESSES = 4
comptime CLUSTER_FN_INTS = 16
comptime CLUSTER_FN_FLOATS = 4
#: The operation list a later tool reads (code, public name, the fit step it runs).
comptime CLUSTER_FN_OPERATIONS = "0 kmeans_plusplus greedy_kmeans_pp_indices;1 estimate_bandwidth estimate_bandwidth_ops;2 get_bin_seeds bin_seeds;3 cluster_optics_dbscan optics_dbscan_ops;4 cluster_optics_xi optics_xi_ops"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _execute(which: Int, source: Int, count: Int, auxiliary: Int, auxiliary_count: Int, ints: List[Int],
             floats: List[Float64]) raises -> ClusterOut:
    """The step on this column's ops: the variants backend the column's XCluster members run (host ops on the CPU
    column, device ops on a GPU column; chosen at compile time)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return VariantsHostBackend.execute(which, source, count, auxiliary, auxiliary_count, ints, floats)
    else:
        return VariantsDeviceBackend.execute(which, source, count, auxiliary, auxiliary_count, ints, floats)


def _f32_field(var name: String, var words: List[Float32], rows: Int, cols: Int) -> ResultArray:
    """A float32 vector (cols 0) or matrix as a RESULT field (one copy of the step's words)."""
    var count = rows * max(cols, 1)
    var bytes = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for k in range(count):  # small-loop(one answer's words, one copy per call)
        dst[k] = words[k]
    if cols == 0:
        return ResultArray(name^, MEMBER_F32, 1, rows, 0, bytes^)
    return ResultArray(name^, MEMBER_F32, 2, rows, cols, bytes^)


def _i32_field(var name: String, var words: List[Int32], count: Int) -> ResultArray:
    var bytes = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for k in range(count):  # small-loop(one answer's words, one copy per call)
        dst[k] = words[k]
    return ResultArray(name^, MEMBER_I32, 1, count, 0, bytes^)


def _i32_matrix_field(var name: String, var words: List[Int32], rows: Int, cols: Int) -> ResultArray:
    var count = rows * cols
    var bytes = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for k in range(count):  # small-loop(one answer's words, one copy per call)
        dst[k] = words[k]
    return ResultArray(name^, MEMBER_I32, 2, rows, cols, bytes^)


def _f64_scalar(var name: String, value: Float64) -> ResultArray:
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    _F64P(unsafe_from_address=Int(bytes.unsafe_ptr()))[] = value
    return ResultArray(name^, MEMBER_F64, 0, 1, 0, bytes^)


def _indices(address: Int, n: Int, mut into: List[Int]) raises:
    """n int64 indices lent by address appended (the ordering, the predecessors), each checked in [-1, n)."""
    var src = _I64P(unsafe_from_address=address)
    for q in range(n):  # small-loop(n indices of one array, once per call)
        var v = Int(src[q])
        if v < -1 or v >= n:
            raise Error("ValueError: mojolearn: an index " + String(v) + " is outside [-1, " + String(n) + ")")
        into.append(v)


def _op_kmeans_plusplus(a: _IntP, q: _IntP, mut fields: List[ResultArray]) raises:
    var n = q[0]
    var d = q[1]
    var k = fn_word_int(q, 2)
    var seed = fn_word_int(q, 3) if fn_given(q, 4) else 0  # None: the fixed seed 0 (AGENTS.md "Unseeded calls")
    var ints: List[Int] = [n, d, k, seed, fn_word_int(q, 9)]
    var out = _execute(ENTRY_KMEANS_PLUSPLUS, a[0], n * d, a[1], n if a[1] != 0 else 0, ints, List[Float64]())
    fields.append(_f32_field(String("centers"), out.f.pop(0), k, d))
    fields.append(_i32_field(String("indices"), out.i.pop(0), k))


def _op_estimate_bandwidth(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    var n = q[0]
    var d = q[1]
    var ints: List[Int] = [n, d, fn_word_int(q, 9), fn_word_int(q, 3) if fn_given(q, 4) else 0]
    var floats: List[Float64] = [f[0]]
    var out = _execute(ENTRY_ESTIMATE_BANDWIDTH, a[0], n * d, 0, 0, ints, floats)
    fields.append(_f64_scalar(String("bandwidth"), out.s[0]))


def _op_bin_seeds(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    var n = q[0]
    var d = q[1]
    var ints: List[Int] = [n, d, fn_word_int(q, 5)]
    var floats: List[Float64] = [f[1]]
    var out = _execute(ENTRY_BIN_SEEDS, a[0], n * d, 0, 0, ints, floats)
    var count = Int(out.s[0])
    fields.append(_f32_field(String("bin_seeds"), out.f.pop(0), count, d))


def _op_dbscan(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    var n = q[0]
    var ints = List[Int](capacity=n + 1)
    ints.append(n)
    _indices(a[2], n, ints)
    var floats: List[Float64] = [f[2]]
    var out = _execute(ENTRY_OPTICS_DBSCAN, a[0], n, a[1], n, ints, floats)
    fields.append(_i32_field(String("labels"), out.i.pop(0), n))


def _op_xi(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """cluster_optics_xi: min_samples (ints 6 its form, floats 3 its value) and min_cluster_size (ints 7 its form,
    2 None: min_samples; floats 0 its value) resolved against n as OPTICS resolves them (`_optics_size`, one body);
    floats 1 xi; ints 8 predecessor_correction."""
    var n = q[0]
    var min_samples = _optics_size(fn_word_int(q, 6), f[3], fn_word_int(q, 6) != 0, n, "min_samples")
    var min_cluster_size = min_samples
    if fn_word_int(q, 7) != 2:
        min_cluster_size = _optics_size(fn_word_int(q, 7), f[0], fn_word_int(q, 7) != 0, n, "min_cluster_size")
    var ints = List[Int](capacity=2 * n + 4)
    ints.append(n)
    ints.append(min_samples)
    ints.append(min_cluster_size)
    ints.append(1 if q[8] != 0 else 0)
    _indices(a[2], n, ints)
    _indices(a[3], n, ints)
    var floats: List[Float64] = [f[1]]
    var out = _execute(ENTRY_OPTICS_XI, a[0], n, 0, 0, ints, floats)
    fields.append(_i32_field(String("labels"), out.i.pop(0), n))
    var clusters = out.i.pop(0)
    var rows = len(clusters) // 2
    fields.append(_i32_matrix_field(String("clusters"), clusters^, rows, 2))


def cluster_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != CLUSTER_FN_ADDRESSES or np != CLUSTER_FN_INTS or nf != CLUSTER_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: cluster function entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[0]:
            raise Error("RuntimeError: cluster function entry: the request layout differs (no first array)")
        var fields = List[ResultArray]()
        if operation == CLUSTER_FN_KMEANS_PLUSPLUS:
            _op_kmeans_plusplus(a, q, fields)
        elif operation == CLUSTER_FN_ESTIMATE_BANDWIDTH:
            _op_estimate_bandwidth(a, q, f, fields)
        elif operation == CLUSTER_FN_GET_BIN_SEEDS:
            _op_bin_seeds(a, q, f, fields)
        elif operation == CLUSTER_FN_OPTICS_DBSCAN:
            _op_dbscan(a, q, f, fields)
        elif operation == CLUSTER_FN_OPTICS_XI:
            _op_xi(a, q, f, fields)
        else:
            raise Error("RuntimeError: unknown cluster function " + String(operation))
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
