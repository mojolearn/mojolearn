# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""neighbors/seam_knn.mojo IN A SPLIT BUILD (sub-lane split-stack-nbr, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py, overlay "neighbors/seam_knn.mojo"): the same names, each whole search made through the nbr
stack unit (core/split_unit.mojo SPLIT_OP_SEAM; capi/split/unit_nbr.mojo answers with the direct call). Once per
whole search (the single form's note): the arguments cross by address (the context, the caller's device buffers and
host pointers, read and written in place), the answer is the unit's result word. Imports no neighbor-search module.

Layout per seam (addresses | ints after the seam id), the unit reads them in this order:
  KNN_SEARCH                     ctx | index, n_index, queries, n_queries, n_features, k, dist, idx, return_sqrt
  KNN_SEARCH_SLOT_QUERIES        ctx, index buf, queries buf, metric_arg (Float32) | n_index, n_queries, n_features,
                                 k, dist, idx, has_metric, metric
  KNN_SELF_SEARCH_SLOT           ctx, data buf, metric_arg | n, n_features, k, dist, idx, has_metric, metric
  KNN_SELF_SEARCH_RESIDENT       ctx, trace, data, out_dist, out_idx | n, n_features, k, return_sqrt
  KNN_SEARCH_DEVICE_RESIDENT     ctx, trace, index, queries, out_dist, out_idx | n_index, n_queries, n_features, k,
                                 return_sqrt, has_metric, metric, metric_arg's float32 bits
  KNN_SELF_SEARCH_DEVICE_INDICES ctx, List[DeviceBuffer[uint32]] the unit appends the answer to | data, n,
                                 n_features, k
  TRUST_EMBEDDED_KNN             ctx, trace, retained | retain, emb_dev_addr, emb, n, d, k1, dist, idx
  HOST_KNN_SEARCH (500)          index, queries, out_dist, out_idx (the caller's Lists), metric_arg | n_index, n_queries,
                                 d, k, metric, return_sqrt
"""
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from core.identity_trace import IdentityTrace
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_NBR
from core.seam_ids_nbr import (
    SEAM_NBR_KNN_SEARCH, SEAM_NBR_KNN_SEARCH_SLOT_QUERIES, SEAM_NBR_KNN_SELF_SEARCH_SLOT,
    SEAM_NBR_KNN_SELF_SEARCH_RESIDENT, SEAM_NBR_KNN_SEARCH_DEVICE_RESIDENT, SEAM_NBR_KNN_SELF_SEARCH_DEVICE_INDICES,
    SEAM_NBR_TRUST_EMBEDDED_KNN, SEAM_NBR_HOST_KNN_SEARCH,
)


def seam_knn_search(
    ctx: DeviceContext,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool = True,
) raises -> Int:
    var addresses: List[Int] = [Int(Pointer(to=ctx))]
    var ints: List[Int] = [Int(index_ptr), n_index, Int(queries_ptr), n_queries, n_features, k, Int(out_dist_ptr),
                           Int(out_idx_ptr), 1 if return_sqrt else 0]
    var answer = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_KNN_SEARCH, addresses, ints^)
    _ = ctx
    return answer


def _slot_queries(
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    has_metric: Bool,
    metric: Int,
    metric_arg: Float32,
) raises -> Int:
    var arg = metric_arg
    var addresses: List[Int] = [Int(Pointer(to=ctx)), Int(Pointer(to=index)),
                                Int(Pointer(to=queries)), Int(Pointer(to=arg))]
    var ints: List[Int] = [n_index, n_queries, n_features, k, Int(out_dist_ptr), Int(out_idx_ptr),
                           1 if has_metric else 0, metric]
    var answer = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_KNN_SEARCH_SLOT_QUERIES, addresses, ints^)
    _ = ctx
    _ = index
    _ = queries
    _ = arg
    return answer


def seam_knn_search_slot_queries(
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
) raises -> Int:
    return _slot_queries(ctx, index, n_index, queries, n_queries, n_features, k, out_dist_ptr, out_idx_ptr, False, 0,
                         Float32(0.0))


def seam_knn_search_slot_queries_metric(
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    metric: Int,
    metric_arg: Float32,
) raises -> Int:
    return _slot_queries(ctx, index, n_index, queries, n_queries, n_features, k, out_dist_ptr, out_idx_ptr, True,
                         metric, metric_arg)


def _self_slot(
    ctx: DeviceContext,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    has_metric: Bool,
    metric: Int,
    metric_arg: Float32,
) raises -> Int:
    var arg = metric_arg
    var addresses: List[Int] = [Int(Pointer(to=ctx)), Int(Pointer(to=data)), Int(Pointer(to=arg))]
    var ints: List[Int] = [n, n_features, k, Int(out_dist_ptr), Int(out_idx_ptr), 1 if has_metric else 0, metric]
    var answer = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_KNN_SELF_SEARCH_SLOT, addresses, ints^)
    _ = ctx
    _ = data
    _ = arg
    return answer


def seam_knn_self_search_slot(
    ctx: DeviceContext,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
) raises -> Int:
    return _self_slot(ctx, data, n, n_features, k, out_dist_ptr, out_idx_ptr, False, 0, Float32(0.0))


def seam_knn_self_search_slot_metric(
    ctx: DeviceContext,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    metric: Int,
    metric_arg: Float32,
) raises -> Int:
    return _self_slot(ctx, data, n, n_features, k, out_dist_ptr, out_idx_ptr, True, metric, metric_arg)


def seam_knn_self_search_resident(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    return_sqrt: Bool = True,
) raises -> Int:
    var addresses: List[Int] = [Int(Pointer(to=ctx)), Int(Pointer(to=trace)), Int(Pointer(to=data)),
                                Int(Pointer(to=out_dist)), Int(Pointer(to=out_idx))]
    var ints: List[Int] = [n, n_features, k, 1 if return_sqrt else 0]
    var answer = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_KNN_SELF_SEARCH_RESIDENT, addresses, ints^)
    _ = ctx
    _ = trace
    _ = data
    _ = out_dist
    _ = out_idx
    return answer


def seam_knn_search_device_resident(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    mut queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    return_sqrt: Bool = True,
) raises -> Int:
    return _device_resident(ctx, trace, index, n_index, queries, n_queries, n_features, k, out_dist, out_idx, return_sqrt,
                            False, 0, Float32(0.0))


def seam_knn_search_device_resident_metric(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    mut queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    metric: Int,
    metric_arg: Float32,
) raises -> Int:
    return _device_resident(ctx, trace, index, n_index, queries, n_queries, n_features, k, out_dist, out_idx, True, True,
                            metric, metric_arg)


def _device_resident(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    mut queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    return_sqrt: Bool,
    has_metric: Bool,
    metric: Int,
    metric_arg: Float32,
) raises -> Int:
    var addresses: List[Int] = [Int(Pointer(to=ctx)), Int(Pointer(to=trace)), Int(Pointer(to=index)),
                                Int(Pointer(to=queries)), Int(Pointer(to=out_dist)),
                                Int(Pointer(to=out_idx))]
    var ints: List[Int] = [n_index, n_queries, n_features, k, 1 if return_sqrt else 0, 1 if has_metric else 0, metric,
                           Int(bitcast[DType.uint32](metric_arg))]
    var answer = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_KNN_SEARCH_DEVICE_RESIDENT, addresses, ints^)
    _ = ctx
    _ = trace
    _ = index
    _ = queries
    _ = out_dist
    _ = out_idx
    return answer


def seam_knn_self_search_device_indices(
    ctx: DeviceContext,
    data_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    n_features: Int,
    k: Int,
) raises -> DeviceBuffer[DType.uint32]:
    var found = List[DeviceBuffer[DType.uint32]]()
    var addresses: List[Int] = [Int(Pointer(to=ctx)), Int(Pointer(to=found))]
    var ints: List[Int] = [Int(data_ptr), n, n_features, k]
    _ = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_KNN_SELF_SEARCH_DEVICE_INDICES, addresses, ints^)
    _ = ctx
    if len(found) != 1:
        raise Error("RuntimeError: mojolearn core: the nbr unit's k-NN search returned no device indices")
    return found.pop()


def seam_trust_embedded_knn(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut retained: List[DeviceBuffer[DType.uint32]],
    retain: Bool,
    emb_dev_addr: Int,
    emb_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    d: Int,
    k1: Int,
    dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
) raises:
    var addresses: List[Int] = [Int(Pointer(to=ctx)), Int(Pointer(to=trace)),
                                Int(Pointer(to=retained))]
    var ints: List[Int] = [1 if retain else 0, emb_dev_addr, Int(emb_ptr), n, d, k1, Int(dist_ptr), Int(idx_ptr)]
    _ = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_TRUST_EMBEDDED_KNN, addresses, ints^)
    _ = ctx
    _ = trace
    _ = retained


def seam_host_knn_search(
    index: List[Float32], n_index: Int,
    queries: List[Float32], n_queries: Int, d: Int, k: Int,
    metric: Int, return_sqrt: Bool,
    mut out_dist: List[Float32], mut out_idx: List[UInt32],
    metric_arg: Float32 = Float32(2.0),
) raises:
    # lane untangle2-map (seam 500): the whole host search in the nbr unit, the caller's Lists by address (read and
    # written in place, no copy); one unit call per search (the oracles call it once per fit / predict / metric)
    var arg = metric_arg
    var addresses: List[Int] = [Int(Pointer(to=index)), Int(Pointer(to=queries)),
                                Int(Pointer(to=out_dist)), Int(Pointer(to=out_idx)),
                                Int(Pointer(to=arg))]
    var ints: List[Int] = [n_index, n_queries, d, k, metric, 1 if return_sqrt else 0]
    _ = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_HOST_KNN_SEARCH, addresses, ints^)
    _ = arg
