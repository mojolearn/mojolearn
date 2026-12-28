# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT scikit-learn's silhouette_score DOES BEFORE ITS DISTANCES (sklearn/metrics/cluster/_unsupervised.py): the drawn sample
(`sample_size`, `random_state`) and the metric's own arguments (`**kwds`: p, w, V, VI), as a new request that
metrics/metrics_fn_cluster.mojo `_silhouette` then reads like any other.

  the sample       `resample.resample` of the rows of X and of the labels, without replacement: the same draws for both. Of a
                   precomputed matrix the sample's columns are `resample.resample_indices` of the same seed, read by the
                   kernel (metrics/silhouette_cells.mojo SIL_COLUMNS). random_state None is the fixed seed 0.
  the distances    a metric the kernel computes (`sil_has_kernel`) without w, V and VI costs no matrix; every other call takes
                   `metrics.pairwise_distances` of X, n x n distances where that function answers them, as a precomputed one.

Both run through the library's exported C functions (core/verify_c.mojo, as an estimator's function form does), so each is the
public function's one body, on this library's device, and no unit compiles another.

CARE: once per call. A call with the default metric and no sample pays the compares of `silhouette_request`. No state."""
from core.c_array_block import CArrayBlock
from core.device_array_rule import device_lend_record, device_lend_word
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.member_abi import MEMBER_F32, MEMBER_I32
from core.member_labels import MEMBER_LABELS_TEXT
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SchemaValue
from core.result_array import RESULT_LAYOUT_DEVICE
from core.result_store import result_at
from core.verify_c import verify_c_function_call, verify_c_function_find, verify_c_result_free
from metrics.metrics_fn_request import (
    FA_PRED, FA_TRUE, FA_WEIGHTS, FF_PARAM, FI_BATCH, FI_CHOICE, FI_COLS, FI_D, FI_FORM, FI_N, FI_PRED_COLS, FI_PRED_DTYPE,
    FI_TRUE_DTYPE, FnFloats, FnWords,
)
from metrics.silhouette_cells import SIL_COLUMNS, sil_check_shape, sil_has_kernel
from neighbors.impl.distance.detail.distance_cells import PD_MINKOWSKI, PD_PRECOMPUTED
from std.memory import bitcast

#: the request's words of the two functions beside the ones every metric names: seuclidean's V and mahalanobis' VI
comptime FA_SIL_V = 20
comptime FA_SIL_VI = 21
#: written here for `_silhouette`: the metric's aux word (metrics/silhouette_cells.mojo)
comptime FI_SIL_AUX = 7
#: and 1 where an array of the request is a RESULT of this call's: it ends with the call, so no scope of the caller's may keep
#: a copy by its address
comptime FI_SIL_OWN = 14

#: the metric names of the words PD_* 0 .. 18 (jensenshannon, 9, is none of scikit-learn's)
comptime _METRICS = "euclidean sqeuclidean cityblock chebyshev minkowski cosine correlation canberra braycurtis jensenshannon seuclidean mahalanobis hamming jaccard dice rogerstanimoto russellrao sokalsneath yule haversine"


struct SilhouetteRequest(Movable):
    """The RESULTs a request's new arrays lie in, freed when this value goes: the caller names it after the run (`keep`)."""
    var results: List[Int]

    def __init__(out self):
        self.results = List[Int]()

    def keep(self):
        """Named after the run that reads the arrays."""
        pass

    def __deinit__(deinit self):
        for k in range(len(self.results)):  # small-loop(at most three calls)
            verify_c_result_free(self.results[k])


def _field(handle: Int, which: Int, mut dtype: Int, mut rows: Int) raises -> Int:
    """The address of the elements of field `which` of RESULT `handle`, its dtype word (with the device bit where they lie on
    the device) and its rows."""
    var held = result_at(handle)
    if which >= len(held[].arrays):
        raise Error("RuntimeError: metrics function entry: a call answered " + String(len(held[].arrays)) + " fields")
    ref one = held[].arrays[which]
    rows = one.rows
    var at = Int(one.data.unsafe_ptr())
    if one.on_device():
        dtype = (one.dtype & ~RESULT_LAYOUT_DEVICE) | DEVICE_ARRAY_BIT
        return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0])
    dtype = one.dtype
    return at


def _lend(mut block: CArrayBlock, key: String, address: Int, dtype_word: Int, dims: List[Int]):
    """One array of the request handed on: the host's words, or the ones lent on the device where they lie."""
    if on_device(dtype_word):
        var dtype = dtype_word & ~DEVICE_ARRAY_BIT
        block.add_described(key, device_lend_record(address, dtype, dims), device_lend_word(dtype), dims)
    else:
        block.add(key, address, dtype_word, dims)


def _called(name: String, keys: List[String], values: List[SchemaValue], block: CArrayBlock,
            mut held: SilhouetteRequest) raises -> Int:
    var handle = verify_c_function_call(verify_c_function_find(name), keys, values, block.keys, block.datas, block.ranks,
                                        block.shapes, block.dtypes, 0, 0)
    held.results.append(handle)
    return handle


def _sampled(a: FnWords, q: FnWords, size: Int, held_columns: Bool, mut held: SilhouetteRequest) raises -> Int:
    """The request over `size` drawn rows (module note); the address of their numbers (int32) for `held_columns`, else 0."""
    var n = q[unsafe_offset=FI_N]
    var seed = Int64(q[unsafe_offset=FI_D])
    var keys: List[String] = ["replace", "n_samples", "random_state"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(size), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, seed, String("")))
    var block = CArrayBlock()
    _lend(block, "arrays", a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], [n, q[unsafe_offset=FI_COLS]])
    _lend(block, "arrays", a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], [n])
    var drawn = _called("resample.resample", keys, values, block, held)
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(block.descs)
    var dtype = 0
    var rows = 0
    var x_at = _field(drawn, 0, dtype, rows)
    var x_dtype = dtype
    var y_at = _field(drawn, 1, dtype, rows)
    var columns = 0
    if held_columns:
        keys.append("n")
        values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(n), String("")))
        var none = CArrayBlock()
        var numbers = _called("resample.resample_indices", keys, values, none, held)
        var item = 0
        var count = 0
        columns = _field(numbers, 0, item, count)
        if item != MEMBER_I32 or count != size:
            raise Error("RuntimeError: metrics function entry: the sample's row numbers are not int32")
    a[unsafe_offset=FA_TRUE] = x_at
    q[unsafe_offset=FI_TRUE_DTYPE] = x_dtype
    a[unsafe_offset=FA_PRED] = y_at
    q[unsafe_offset=FI_PRED_DTYPE] = dtype
    q[unsafe_offset=FI_N] = size
    return columns


def silhouette_request(a: FnWords, q: FnWords, f: FnFloats, samples: Bool, mut held: SilhouetteRequest) raises:
    """The request of silhouette_score or silhouette_samples as `_silhouette` reads it (module note)."""
    var caller = String("silhouette_samples") if samples else String("silhouette_score")
    var metric = q[unsafe_offset=FI_CHOICE]
    var given = a[unsafe_offset=FA_WEIGHTS] != 0 or a[unsafe_offset=FA_SIL_V] != 0 or a[unsafe_offset=FA_SIL_VI] != 0
    var with_p = q[unsafe_offset=FI_FORM] != 0
    var cols = q[unsafe_offset=FI_COLS]
    sil_check_shape(metric, q[unsafe_offset=FI_N], cols)
    if metric == PD_PRECOMPUTED and (given or with_p):
        raise Error("TypeError: mojolearn " + caller + ": metric='precomputed' takes no p, w, V or VI")
    var p = f[unsafe_offset=FF_PARAM] if with_p else 2.0
    if with_p and metric != PD_MINKOWSKI:
        raise Error("TypeError: mojolearn " + caller + ": p is an argument of metric='minkowski'")
    if metric == PD_MINKOWSKI and not p > 0.0:
        raise Error("ValueError: p must be greater than 0")
    q[unsafe_offset=FI_SIL_AUX] = Int(bitcast[DType.uint32](Float32(p))) if metric == PD_MINKOWSKI else 0
    # (text labels, and labels of more than one column, keep their refusal: nothing is drawn of them)
    var size = 0 if samples else q[unsafe_offset=FI_BATCH]
    if (size > 0 and q[unsafe_offset=FI_N] > 0 and q[unsafe_offset=FI_PRED_COLS] <= 1
            and (q[unsafe_offset=FI_PRED_DTYPE] & ~DEVICE_ARRAY_BIT) != MEMBER_LABELS_TEXT):
        var columns = _sampled(a, q, min(size, q[unsafe_offset=FI_N]), metric == PD_PRECOMPUTED, held)
        q[unsafe_offset=FI_SIL_OWN] = 1
        if metric == PD_PRECOMPUTED:
            q[unsafe_offset=FI_CHOICE] = SIL_COLUMNS
            q[unsafe_offset=FI_SIL_AUX] = columns
    if sil_has_kernel(metric) and not given:
        return
    var n = q[unsafe_offset=FI_N]
    var keys: List[String] = ["metric"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(_METRICS.split(" ")[metric])))
    if with_p:
        keys.append("p")
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, p, String("")))
    var block = CArrayBlock()
    _lend(block, "X", a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], [n, cols])
    if a[unsafe_offset=FA_WEIGHTS] != 0:
        block.add("w", a[unsafe_offset=FA_WEIGHTS], MEMBER_F32, [cols])
    if a[unsafe_offset=FA_SIL_V] != 0:
        block.add("V", a[unsafe_offset=FA_SIL_V], MEMBER_F32, [cols])
    if a[unsafe_offset=FA_SIL_VI] != 0:
        block.add("VI", a[unsafe_offset=FA_SIL_VI], MEMBER_F32, [cols, cols])
    var distances = _called("metrics.pairwise_distances", keys, values, block, held)
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(block.descs)
    var dtype = 0
    var rows = 0
    a[unsafe_offset=FA_TRUE] = _field(distances, 0, dtype, rows)
    q[unsafe_offset=FI_TRUE_DTYPE] = dtype
    q[unsafe_offset=FI_COLS] = n
    q[unsafe_offset=FI_CHOICE] = PD_PRECOMPUTED
    q[unsafe_offset=FI_SIL_AUX] = 0
    q[unsafe_offset=FI_SIL_OWN] = 1
