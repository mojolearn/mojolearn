# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT scikit-learn's silhouette_score DOES BEFORE ITS DISTANCES (sklearn/metrics/cluster/_unsupervised.py): the drawn sample
(`sample_size`, `random_state`) and the metric's own arguments (`**kwds`: p, w, V, VI), as a new request that
metrics/metrics_fn_cluster.mojo `_silhouette` then reads like any other.

  the sample       the row numbers are `resample.resample_indices` without replacement, drawn by the library's counter-based
                   stream on this library's device (random_state None: the fixed seed 0); they come home, for a run is told
                   its rows by the host. The rows of X, the labels and, of a precomputed matrix, the sample's columns are
                   gathered where the run reads them: a GPU library puts a host array on the device whole, once, and gathers
                   there (core/device_store.mojo `take_rows`, `columns`: the one gather of every resident input), so no value
                   of X and no label comes back; the CPU library gathers over its cores.
  the distances    a metric the kernel computes (`sil_has_kernel`) without w, V and VI costs no matrix; every other call takes
                   `metrics.pairwise_distances` of the (sampled) X, n x n distances, as a precomputed matrix of the library's
                   own. A GPU library lends X on the device, so the distances are made there and stay.

Both functions run through the library's exported C functions (core/verify_c.mojo, as an estimator's function form does), so
each is the public function's one body, on this library's device, and no unit compiles another.

WHAT IT LEAVES: an array that lies on the device is the hand-off word of a slot in its address and the plain dtype in its
dtype word, as metrics/metrics_fn_lent.mojo `fn_lent_request` leaves a lent one.

CARE: once per call. A call with the default metric and no sample pays the compares of `silhouette_request`. No state."""
from core.admitted_rows_gather import admitted_gather_rows_f32
from core.c_array_block import CArrayBlock
from core.device_array_rule import device_lend_record, device_lend_word
from core.device_lent import lent_address
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fold_x_device import FOLD_X_STORE
from core.fold_x_word import fold_x_slot, fold_x_word
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from core.hostptr import read_i32
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SchemaValue
from core.result_store import result_at
from core.session_context import sequence_ctx
from core.verify_c import verify_c_function_call, verify_c_function_find, verify_c_result_free
from metrics.metric_lent import MetricLent
from metrics.metrics_fn_labels import fn_i32_labels, fn_i32_shape, fn_label_cols
from metrics.metrics_fn_request import (
    FA_PRED, FA_PRED_CODES, FA_TRUE, FA_WEIGHTS, FF_PARAM, FI_BATCH, FI_CHOICE, FI_COLS, FI_D, FI_FORM, FI_N, FI_PRED_COLS,
    FI_PRED_DTYPE, FI_TRUE_DTYPE, FnFloats, FnWords,
)
from metrics.silhouette_cells import SIL_OURS, sil_check_shape, sil_has_kernel
from neighbors.impl.distance.detail.distance_cells import PD_CHEBYSHEV, PD_MINKOWSKI, PD_PRECOMPUTED
from std.memory import bitcast

#: the request's words of the two functions beside the ones every metric names: seuclidean's V and mahalanobis' VI
comptime FA_SIL_V = 20
comptime FA_SIL_VI = 21
#: written here for `_silhouette`: the metric's number (metrics/silhouette_cells.mojo)
comptime FI_SIL_AUX = 7


def _metric_name(metric: Int) -> String:
    """pairwise_distances' name of a metric word (PD_*); jensenshannon is none of scikit-learn's, and no word of a request."""
    var names: List[String] = [
        "euclidean", "sqeuclidean", "cityblock", "chebyshev", "minkowski", "cosine", "correlation", "canberra", "braycurtis",
        "jensenshannon", "seuclidean", "mahalanobis", "hamming", "jaccard", "dice", "rogerstanimoto", "russellrao",
        "sokalsneath", "yule", "haversine",
    ]
    return names[metric].copy()


struct SilhouetteRequest(Movable):
    """What the request's new arrays lie in: the RESULTs of the functions called, freed when this value goes, and the CPU
    library's gathered sample. The caller names it after the run (`keep`), and after the slots that view a RESULT."""
    var results: List[Int]
    var rows: List[List[Float32]]
    var labels: List[Int32]

    def __init__(out self):
        self.results = List[Int]()
        self.rows = List[List[Float32]]()
        self.labels = List[Int32]()

    def keep(self):
        """Named after the run that reads the arrays."""
        pass

    def __deinit__(deinit self):
        for k in range(len(self.results)):  # small-loop(at most two calls)
            verify_c_result_free(self.results[k])


def _called(name: String, keys: List[String], values: List[SchemaValue], block: CArrayBlock,
            mut held: SilhouetteRequest) raises -> Int:
    """Function `name` through its C function; its RESULT, held for the call."""
    var handle = verify_c_function_call(verify_c_function_find(name), keys, values, block.keys, block.datas, block.ranks,
                                        block.shapes, block.dtypes, 0, 0)
    held.results.append(handle)
    return handle


def _drawn(n: Int, size: Int, seed: Int, mut held: SilhouetteRequest) raises -> List[Int32]:
    """The `size` row numbers of the sample, in the drawn order."""
    var keys: List[String] = ["n", "n_samples", "replace", "random_state"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(n), Int64(n), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(size), Int64(size), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(seed), Int64(seed), String("")))
    var none = CArrayBlock()
    var found = result_at(_called("resample.resample_indices", keys, values, none, held))
    if len(found[].arrays) < 1 or found[].arrays[0].dtype != MEMBER_I32 or found[].arrays[0].rows != size:
        raise Error("RuntimeError: metrics function entry: the sample's row numbers are not int32")
    return read_i32(Int(found[].arrays[0].data.unsafe_ptr()), size)


def _slot(address: Int, dtype: Int, words: Int, mut lent: MetricLent) raises -> Int:
    """The slot of an array of the request, `words` 4-byte words: a lent one's own words, or a host one put on the device."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a device array in the CPU library")
    else:
        if address < 0:
            return fold_x_slot(address)
        if on_device(dtype):
            return lent.slots.slot(address, words)
        var made = FOLD_X_STORE.get_or_create_ptr()[].put(sequence_ctx(), address, words)
        return _own(made, lent)


def _own(slot: Int, mut lent: MetricLent) -> Int:
    """A slot this call made, freed with its lent ones."""
    lent.slots.ids.append(slot)
    return slot


def _square(rows: List[Float32], size: Int, n: Int, numbers: List[Int32]) -> List[Float32]:
    """Columns `numbers` of the `size` rows of n words: the sample's own distances, over the host's cores."""
    var made = List[Float32](length=size * size, fill=Float32(0.0))
    var to = host_list_ptr(made)
    var tasks = host_predict_task_count_work(size, size * size)
    var chunk = host_predict_chunk(size, tasks)

    def _rows(t: Int) {imm rows, imm numbers, imm to, imm size, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, size)):  # native data loop (one task's rows)
            for j in range(size):
                to.unsafe_store(i * size + j, rows[i * n + Int(numbers[j])])

    host_parallelize(_rows, tasks)
    return made^


def _sampled(a: FnWords, q: FnWords, size: Int, square: Bool, mut lent: MetricLent, mut held: SilhouetteRequest) raises:
    """The request over `size` drawn rows (module note); `square`: X is a distance matrix, whose columns are drawn too."""
    var n = q[unsafe_offset=FI_N]
    var cols = q[unsafe_offset=FI_COLS]
    # the labels as int32 words (whole numbers, or texts by their sorted order: `fn_i32_labels`), or the lent ones as they are
    var labels = a[unsafe_offset=FA_PRED]
    var dtype = q[unsafe_offset=FI_PRED_DTYPE]
    var narrowed = List[Int32]()
    var label_cols = fn_label_cols(q[unsafe_offset=FI_PRED_COLS], dtype)
    if on_device(dtype):
        fn_i32_shape(n, label_cols, "labels")
    else:
        labels = fn_i32_labels(labels, dtype, n, label_cols, "labels", narrowed)
        dtype = MEMBER_I32
    var numbers = _drawn(n, size, q[unsafe_offset=FI_D], held)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var x = List[Float32](length=size * cols, fill=Float32(0.0))
        _ = admitted_gather_rows_f32[DType.int32](a[unsafe_offset=FA_TRUE], n, cols, Int(numbers.unsafe_ptr()), size,
                                                  Int(x.unsafe_ptr()))
        held.labels = List[Int32](length=size, fill=Int32(0))
        # (the gather moves 4-byte words, whatever they hold)
        _ = admitted_gather_rows_f32[DType.int32](labels, n, 1, Int(numbers.unsafe_ptr()), size, Int(held.labels.unsafe_ptr()))
        if square:
            held.rows.append(_square(x, size, n, numbers))
        else:
            held.rows.append(x^)
        a[unsafe_offset=FA_TRUE] = Int(held.rows[0].unsafe_ptr())
        a[unsafe_offset=FA_PRED] = Int(held.labels.unsafe_ptr())
        q[unsafe_offset=FI_PRED_DTYPE] = MEMBER_I32
    else:
        var ctx = sequence_ctx()
        var store = FOLD_X_STORE.get_or_create_ptr()
        var at = List[Int64](capacity=size)
        for r in range(size):  # small-loop(the sample's row numbers, no row data)
            at.append(Int64(Int(numbers[r])))
        var whole_x = _slot(a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], n * cols, lent)
        var x = store[].take_rows(ctx, whole_x, cols, Int(at.unsafe_ptr()), size)
        _ = _own(x, lent)
        if square:
            var both = store[].create(ctx, size * size)
            _ = _own(both, lent)
            store[].columns(ctx, x, size, n, Int(numbers.unsafe_ptr()), size, both, size, 0, Float32(1.0), False)
            x = both
        var plain = dtype & ~DEVICE_ARRAY_BIT
        var item = 2 if plain == MEMBER_I64 else 1  # (a lent side is int32 or int64)
        var whole_y = _slot(labels, dtype, n * item, lent)
        var y = store[].take_rows(ctx, whole_y, item, Int(at.unsafe_ptr()), size)
        _ = _own(y, lent)
        a[unsafe_offset=FA_TRUE] = fold_x_word(x)
        a[unsafe_offset=FA_PRED] = fold_x_word(y)
        a[unsafe_offset=FA_PRED_CODES] = lent.codes(size)
        q[unsafe_offset=FI_PRED_DTYPE] = plain
        _ = len(at)  # read through its address above
    q[unsafe_offset=FI_TRUE_DTYPE] = MEMBER_F32
    q[unsafe_offset=FI_N] = size
    q[unsafe_offset=FI_PRED_COLS] = 1
    if square:
        q[unsafe_offset=FI_COLS] = size
    _ = len(numbers)  # read through their addresses above
    _ = len(narrowed)


def _matrix(a: FnWords, q: FnWords, metric: Int, p: Float64, with_p: Bool, mut lent: MetricLent,
            mut held: SilhouetteRequest) raises:
    """The request over the n x n distances of X's rows (module note)."""
    var n = q[unsafe_offset=FI_N]
    var cols = q[unsafe_offset=FI_COLS]
    var keys: List[String] = ["metric"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, _metric_name(metric)))
    if with_p:
        keys.append("p")
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, p, String("")))
    var block = CArrayBlock()
    var dims: List[Int] = [n, cols]
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        block.add("X", a[unsafe_offset=FA_TRUE], MEMBER_F32, dims)
    else:
        var slot = _slot(a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], n * cols, lent)
        block.add_described("X", device_lend_record(lent_address(fold_x_word(slot), n * cols), MEMBER_F32, dims),
                            device_lend_word(MEMBER_F32), dims)
    if a[unsafe_offset=FA_WEIGHTS] != 0:
        block.add("w", a[unsafe_offset=FA_WEIGHTS], MEMBER_F32, [cols])
    if a[unsafe_offset=FA_SIL_V] != 0:
        block.add("V", a[unsafe_offset=FA_SIL_V], MEMBER_F32, [cols])
    if a[unsafe_offset=FA_SIL_VI] != 0:
        block.add("VI", a[unsafe_offset=FA_SIL_VI], MEMBER_F32, [cols, cols])
    var made = result_at(_called("metrics.pairwise_distances", keys, values, block, held))
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(block.descs)
    if len(made[].arrays) < 1 or made[].arrays[0].rows != n:
        raise Error("RuntimeError: metrics function entry: pairwise_distances did not answer the rows' distances")
    if made[].arrays[0].on_device():
        a[unsafe_offset=FA_TRUE] = lent.slots.word(made[].arrays[0].device_word(0), n * n, True)
    else:
        a[unsafe_offset=FA_TRUE] = Int(made[].arrays[0].data.unsafe_ptr())
    q[unsafe_offset=FI_TRUE_DTYPE] = MEMBER_F32
    q[unsafe_offset=FI_COLS] = n
    q[unsafe_offset=FI_CHOICE] = PD_PRECOMPUTED
    q[unsafe_offset=FI_SIL_AUX] = SIL_OURS


def silhouette_request(a: FnWords, q: FnWords, f: FnFloats, samples: Bool, mut lent: MetricLent,
                       mut held: SilhouetteRequest) raises:
    """The request of silhouette_score or silhouette_samples as `_silhouette` reads it (module note). `lent`: the call's
    slots, whose views of a RESULT end before `held` does."""
    var caller = String("silhouette_samples") if samples else String("silhouette_score")
    var metric = q[unsafe_offset=FI_CHOICE]
    var given = a[unsafe_offset=FA_WEIGHTS] != 0 or a[unsafe_offset=FA_SIL_V] != 0 or a[unsafe_offset=FA_SIL_VI] != 0
    var with_p = q[unsafe_offset=FI_FORM] != 0
    sil_check_shape(metric, q[unsafe_offset=FI_N], q[unsafe_offset=FI_COLS])
    if metric == PD_PRECOMPUTED and (given or with_p):
        raise Error("TypeError: mojolearn " + caller + ": metric='precomputed' takes no p, w, V or VI")
    var p = f[unsafe_offset=FF_PARAM] if with_p else 2.0
    if with_p and metric != PD_MINKOWSKI:
        raise Error("TypeError: mojolearn " + caller + ": p is an argument of metric='minkowski'")
    q[unsafe_offset=FI_SIL_AUX] = 0
    if metric == PD_MINKOWSKI:
        # pairwise_distances' own rules of p (spatial/distance_fn_entry.mojo `_metric_values`): above 0, and infinity is Chebyshev
        var power = Float32(p)
        if not power > Float32(0.0):
            raise Error("ValueError: p must be greater than 0")
        if power < Float32(1.1754943508222875e-38):
            raise Error("ValueError: mojolearn " + caller + ": p = " + String(power) + " is subnormal in float32; the flush policy "
                        + "differs by device, so it cannot be one arithmetic: pass a larger p")
        q[unsafe_offset=FI_SIL_AUX] = Int(bitcast[DType.uint32](power))
        if power == bitcast[DType.float32](UInt32(0x7F800000)) and not given:
            metric = PD_CHEBYSHEV
            q[unsafe_offset=FI_CHOICE] = metric
    # (an empty X or X without columns keeps its refusal: nothing is drawn or computed of it)
    if q[unsafe_offset=FI_N] < 1 or q[unsafe_offset=FI_COLS] < 1:
        return
    var size = 0 if samples else q[unsafe_offset=FI_BATCH]
    if size > 0:
        _sampled(a, q, min(size, q[unsafe_offset=FI_N]), metric == PD_PRECOMPUTED, lent, held)
    if not sil_has_kernel(metric) or given:
        _matrix(a, q, metric, p, with_p, lent, held)
