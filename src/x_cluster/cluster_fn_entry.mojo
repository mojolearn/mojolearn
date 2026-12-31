# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER STEP FUNCTIONS' TYPED ENTRY (lane w520-s3a, 2026-12-20): scikit-learn 1.9.1's functions that are one
step of a clustering fit, `sklearn.cluster.kmeans_plusplus`, `estimate_bandwidth`, `get_bin_seeds`,
`cluster_optics_dbscan` and `cluster_optics_xi`, through the generic C function call (table
mojolearn.cluster.functions.v1, routed by cluster/function_rows_cluster.mojo). ONE BODY: each runs the very step its
fit runs (x_cluster/cluster_fn.mojo) on this column's ops, chosen at compile time: the CPU column's HostOps, a GPU
column's DeviceOps, so the GPU path is GPU only, as the fits'. No estimator is made.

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
  every op  ints 10 + k the dtype word of address k: with core/device_write.mojo's device bit the array is read where it
            lies on the device, and the call's array answers stay there (lane w913b). sample_weight's is ints 11 (lane
            w997: the seeding reads the weights from a slot of the column). A bandwidth is a number, and the clusters of
            cluster_optics_xi, found on the device, come home as the list the body answers (x_cluster/optics_xi_device.mojo):
            host values.
  result    the RESULT handle this entry mints (core/result_store.mojo `result_mint`; "entry_result")

CARE: once per call: each array one slot, one step on the column (the step's own cells, parallel inside), the answer
minted. State: none.
"""
from core.device_write import on_device
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.fn_words import fn_given, fn_word_int
from core.hostptr import read_f32
from core.result_store import ResultArray, result_mint
from core.result_words import result_words
from x_cluster.cluster_fn import bin_seeds_run, estimate_bandwidth_run, host_rows, kmeans_plusplus_run
from x_cluster.device_ops import DeviceOps, x_cluster_fn_ctx
from x_cluster.host.host_ops import HostOps
from x_cluster.lent_slots import ClusterAnswers, lend_index
from x_cluster.ops import ClusterOps
from x_cluster.optics import optics_xi_slots
from x_cluster.xcluster_member import _optics_size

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
comptime CLUSTER_FN_OPERATIONS = "0 kmeans_plusplus kmeans_plusplus_run;1 estimate_bandwidth estimate_bandwidth_run;2 get_bin_seeds bin_seeds_run;3 cluster_optics_dbscan optics_dbscan;4 cluster_optics_xi optics_xi_slots"
#: the dtype word of address 0; address k's is k after it
comptime _DTYPES = 10

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


@always_inline
def _there(q: _IntP, k: Int) -> Bool:
    """Whether the array of address k lies on the device."""
    return on_device(q[unsafe_offset=_DTYPES + k])


def _op_kmeans_plusplus[O: ClusterOps](mut ops: O, a: _IntP, q: _IntP, mut fields: List[ResultArray]) raises:
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var k = fn_word_int(q, 2)
    var seed = fn_word_int(q, 3) if fn_given(q, 4) else 0  # None: the fixed seed 0 (AGENTS.md "Unseeded calls")
    var there = _there(q, 0)
    var xs = ops.lend(a[unsafe_offset=0], n * d, there)
    # lane w997 (OPEN_WORK E0 w913b (5)): sample_weight read where it lies. It goes into a float slot of the column
    # as X does (`lend`: a device array's words lent with no copy, host words put there once), and the seeding reads
    # the slot. Before: a host copy into a list here, then the seeding's upload of the list, and a weight given on
    # the device had to come home first.
    var weights = List[Float32]()
    var ws = ops.lend(a[unsafe_offset=1], n, _there(q, 1)) if a[unsafe_offset=1] != 0 else -1
    var picks = kmeans_plusplus_run(ops, xs, n, d, k, seed, fn_word_int(q, 9), weights, ws)
    if not there:  # (X is here: the k rows are taken from it, and the row numbers alone come down)
        var rows = ops.get_i(picks, k)
        fields.append(result_words(String("centers"), host_rows(a[unsafe_offset=0], d, rows), 2, d))
        fields.append(result_words(String("indices"), rows))
        return
    var centers = ops.alloc(k * d)
    ops.gather_rows(xs, d, picks, k, centers)
    var answers = ClusterAnswers(True)
    answers.floats(ops, String("centers"), centers, [k, d], fields)
    answers.ints(ops, String("indices"), picks, k, fields)
    answers.done(ops, fields)


def _op_estimate_bandwidth[O: ClusterOps](
    mut ops: O, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]
) raises:
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var width: List[Float64] = [estimate_bandwidth_run(
        ops, a[unsafe_offset=0], _there(q, 0), n, d, f[unsafe_offset=0], fn_word_int(q, 9), fn_word_int(q, 3) if fn_given(q, 4) else 0)]
    fields.append(result_words(String("bandwidth"), width, 0))


def _op_bin_seeds[O: ClusterOps](mut ops: O, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """scikit-learn's get_bin_seeds returns X itself when bin_size is 0 or when every row is its own bin."""
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var there = _there(q, 0)
    var bin_size = Float32(f[unsafe_offset=1])
    var count = n
    var seeds = -1
    if bin_size != Float32(0) or there:
        var xs = ops.lend(a[unsafe_offset=0], n * d, there)
        seeds = xs
        if bin_size != Float32(0):
            count = bin_seeds_run(ops, xs, n, d, bin_size, fn_word_int(q, 5), seeds)
    if count == n and not there:
        fields.append(result_words(String("bin_seeds"), read_f32(a[unsafe_offset=0], n * d), 2, d))  # (X is here: no download)
        return
    var answers = ClusterAnswers(there)
    answers.floats(ops, String("bin_seeds"), seeds, [count, d], fields)
    answers.done(ops, fields)


def _op_dbscan[O: ClusterOps](mut ops: O, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    var n = q[unsafe_offset=0]
    var ordering = lend_index(ops, a[unsafe_offset=2], 0, n, q[unsafe_offset=_DTYPES + 2])
    var reach = ops.lend(a[unsafe_offset=0], n, _there(q, 0))
    var core = ops.lend(a[unsafe_offset=1], n, _there(q, 1))
    var labels = ops.zeros_i(n)
    ops.optics_dbscan(ordering, reach, core, n, Float32(f[unsafe_offset=2]), labels)
    var answers = ClusterAnswers(_there(q, 0) or _there(q, 1) or _there(q, 2))
    answers.ints(ops, String("labels"), labels, n, fields)
    answers.done(ops, fields)


def _op_xi[O: ClusterOps](mut ops: O, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """cluster_optics_xi: min_samples (ints 6 its form, floats 3 its value) and min_cluster_size (ints 7 its form,
    2 None: min_samples; floats 0 its value) resolved against n as OPTICS resolves them (`_optics_size`, one body);
    floats 1 xi; ints 8 predecessor_correction."""
    var n = q[unsafe_offset=0]
    var min_samples = _optics_size(fn_word_int(q, 6), f[unsafe_offset=3], fn_word_int(q, 6) != 0, n, "min_samples")
    var min_cluster_size = min_samples
    if fn_word_int(q, 7) != 2:
        min_cluster_size = _optics_size(fn_word_int(q, 7), f[unsafe_offset=0], fn_word_int(q, 7) != 0, n, "min_cluster_size")
    var ordering = lend_index(ops, a[unsafe_offset=2], 0, n, q[unsafe_offset=_DTYPES + 2])
    var predecessor = lend_index(ops, a[unsafe_offset=3], -1, n, q[unsafe_offset=_DTYPES + 3])
    var slots: List[Int] = [ordering, ops.lend(a[unsafe_offset=0], n, _there(q, 0)), predecessor]
    var labels = ops.zeros_i(n)
    var clusters = optics_xi_slots(ops, slots, n, f[unsafe_offset=1], min_samples, min_cluster_size, q[unsafe_offset=8] != 0, labels)
    var answers = ClusterAnswers(_there(q, 0) or _there(q, 2) or _there(q, 3))
    answers.ints(ops, String("labels"), labels, n, fields)
    answers.done(ops, fields)
    fields.append(result_words(String("clusters"), clusters, 2, 2))


def _run[O: ClusterOps](mut ops: O, operation: Int, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """One operation on this column's ops."""
    if operation == CLUSTER_FN_KMEANS_PLUSPLUS:
        _op_kmeans_plusplus(ops, a, q, fields)
    elif operation == CLUSTER_FN_ESTIMATE_BANDWIDTH:
        _op_estimate_bandwidth(ops, a, q, f, fields)
    elif operation == CLUSTER_FN_GET_BIN_SEEDS:
        _op_bin_seeds(ops, a, q, f, fields)
    elif operation == CLUSTER_FN_OPTICS_DBSCAN:
        _op_dbscan(ops, a, q, f, fields)
    elif operation == CLUSTER_FN_OPTICS_XI:
        _op_xi(ops, a, q, f, fields)
    else:
        raise Error("RuntimeError: unknown cluster function " + String(operation))


def cluster_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != CLUSTER_FN_ADDRESSES or np != CLUSTER_FN_INTS or nf != CLUSTER_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: cluster function entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[unsafe_offset=0]:
            raise Error("RuntimeError: cluster function entry: the request layout differs (no first array)")
        var fields = List[ResultArray]()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var ops = HostOps()
            _run(ops, operation, a, q, f, fields)
            _ = ops^
        else:
            var ops = DeviceOps(x_cluster_fn_ctx())
            _run(ops, operation, a, q, f, fields)
            _ = ops^
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
