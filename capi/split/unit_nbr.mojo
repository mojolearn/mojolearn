# SPDX-License-Identifier: Apache-2.0
"""THE NEIGHBOR-SEARCH STACK UNIT of the split C library (sub-lane split-stack-nbr, round 3, 2026-12-08;
core/split_unit.mojo): neighbors/, x_neighbors/, x_ann/ and ivf/ compiled once, for every family unit that uses the
neighbor search (cluster, decomposition, kernel, stats, prepsel, metricsfn, meta). It serves no member family and no
function table: it answers HELLO and the stack's seams (neighbors/seam_ids.mojo, range 300-349) with the direct
call, as the single library's seam modules (neighbors/seam_*.mojo, x_ann/seam_*.mojo) make it inline:
  - SEAM_NBR_ENTRY / SEAM_NBR_OPS_PUBLISHER: the stack's entry tables, once per route or function plan;
  - (the k-NN search and graph seams are added below as they are written).
Every seam is called once per route, plan, whole search or whole graph build: never per row, element or iteration.
Exports `mjunit_nbr_v1` only."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_put_result, split_unit_fail, split_not_here,
)
from core.split_unit_map import SPLIT_UNIT_NBR
from neighbors.seam_ids import (
    SEAM_NBR_ENTRY, SEAM_NBR_OPS_PUBLISHER,
    NBR_TABLE_XN_HOST, NBR_TABLE_XN_DEVICE, NBR_TABLE_ANN_HOST, NBR_TABLE_ANN_DEVICE,
    NBR_TABLE_NB_HOST, NBR_TABLE_NB_DEVICE, NBR_TABLE_IVF_HOST, NBR_TABLE_IVF_DEVICE,
)
from x_neighbors.native_descriptor_host import xn_native_v1 as xn_native_host_v1
from x_neighbors.native_descriptor_device import xn_native_v1 as xn_native_device_v1
from x_ann.ops_entry_host import ann_ops_host_v1
from x_ann.ops_entry_device import ann_ops_device_v1
from neighbors.ops_entry_host import NEIGHBORS_OPS_HOST_API, neighbors_ops_host_v1
from neighbors.ops_entry_device import NEIGHBORS_OPS_DEVICE_API, neighbors_ops_device_v1
from ivf.ops_entry_host_build import ivf_ops_host_v1
from ivf.ops_entry_device import ivf_ops_device_v1


def _code_of(entry: NativeDescriptorCall) -> Int:
    """The code address of a thin C entry (core/split_unit.mojo `_split_locate`'s form)."""
    var held = entry
    var code = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return code


def _entry_code(table: Int) raises -> Int:
    if table == NBR_TABLE_XN_HOST:
        return _code_of(xn_native_host_v1)
    if table == NBR_TABLE_XN_DEVICE:
        return _code_of(xn_native_device_v1)
    if table == NBR_TABLE_ANN_HOST:
        return _code_of(ann_ops_host_v1)
    if table == NBR_TABLE_ANN_DEVICE:
        return _code_of(ann_ops_device_v1)
    if table == NBR_TABLE_NB_HOST:
        return _code_of(neighbors_ops_host_v1)
    if table == NBR_TABLE_NB_DEVICE:
        return _code_of(neighbors_ops_device_v1)
    if table == NBR_TABLE_IVF_HOST:
        return _code_of(ivf_ops_host_v1)
    if table == NBR_TABLE_IVF_DEVICE:
        return _code_of(ivf_ops_device_v1)
    raise split_not_here("nbr", "entry table " + String(table))


def _publisher(device: Int) raises -> Int:
    if device == 0:
        var api = NEIGHBORS_OPS_HOST_API.get_or_create_ptr()
        return Int(api[].entries.unsafe_ptr())
    var api = NEIGHBORS_OPS_DEVICE_API.get_or_create_ptr()
    return Int(api[].entries.unsafe_ptr())


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NBR_ENTRY:
        split_put_result(result, _entry_code(split_int(pp, np, 1)))
    elif seam == SEAM_NBR_OPS_PUBLISHER:
        split_put_result(result, _publisher(split_int(pp, np, 1)))
    else:
        raise split_not_here("nbr", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NBR, aa, na)
    elif operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
    else:
        # a stack unit routes no family and no function table: the map never sends it a route question
        raise split_not_here("nbr", "operation " + String(operation))


@export
def mjunit_nbr_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
