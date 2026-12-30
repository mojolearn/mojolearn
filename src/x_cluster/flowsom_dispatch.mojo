# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed transport of the FlowSOM operations (core/flowsom_api.mojo) into x_cluster/flowsom.mojo on one column's ops
(lane flowsom-1, 2026-11-29). The device and host tables (flowsom_device.mojo, flowsom_host.mojo) call these."""
from std.memory import unsafe_memcpy
from core.hostptr import read_f32
from x_cluster.flowsom_api import (
    FLOWSOM_MODE, FLOWSOM_SOM, FLOWSOM_FIT, FLOWSOM_MAP, FLOWSOM_NA, FLOWSOM_NP, FLOWSOM_NF, FLOWSOM_INIT_GIVEN,
    FlowsomResult,
)
from x_cluster.ops import ClusterOps
from x_cluster.flowsom import SomParams, MetaParams, flowsom_som, flowsom_fit, flowsom_map


from core.request_words import request_int as _word, request_real as _real  # the one reading of a request's words


def flowsom_check(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    if result == 0 or (na > 0 and aa == 0) or (np > 0 and pp == 0) or (nf > 0 and ff == 0):
        raise Error("flowsom ABI: missing request or result span")
    if operation == FLOWSOM_MODE:
        if na != 0 or np != 0 or nf != 0:
            raise Error("flowsom ABI: mode takes no arguments")
        return
    if operation != FLOWSOM_SOM and operation != FLOWSOM_FIT and operation != FLOWSOM_MAP:
        raise Error("flowsom ABI: unknown operation")
    if na != FLOWSOM_NA or np != FLOWSOM_NP or nf != FLOWSOM_NF or _word(aa, 0) == 0 or _word(aa, 4) == 0:
        raise Error("flowsom ABI: invalid request")


def flowsom_answer(result: Int, value: Int):
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value


def _i32(address: Int, count: Int) -> List[Int32]:
    var out_values = List[Int32](length=count, fill=Int32(0))
    if address != 0 and count > 0:
        unsafe_memcpy(dest=out_values.unsafe_ptr(),
                      src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address), count=count)
    return out_values^


def flowsom_run[O: ClusterOps](mut ops: O, operation: Int, aa: Int, pp: Int, ff: Int, x_slot: Int = -1) raises:
    """One operation: the request words read into the driver's typed parameters, the result moved into the
    caller's slot (`FlowsomResultSlot`). `x_slot`: `flowsom_map`'s."""
    var n = _word(pp, 0)
    var d = _word(pp, 1)
    var xdim = _word(pp, 2)
    var ydim = _word(pp, 3)
    var m = _word(pp, 17)
    if n < 1 or d < 1 or m < 1:
        raise Error("flowsom ABI: invalid sizes")
    var x = List[Float32]()
    if x_slot < 0:
        x = read_f32(_word(aa, 0), n * d)
    var imp = List[Float32]()
    var has_imp = _word(aa, 2) != 0
    if has_imp:
        imp = read_f32(_word(aa, 2), d)
    var fitted: FlowsomResult
    var dst = MutPointer[FlowsomResult, MutUntrackedOrigin](unsafe_from_address=_word(aa, 4))
    ops.leave_to(dst[].labels_there)  # (a fit_predict's; 0 of every other request)
    if operation == FLOWSOM_MAP:
        if _word(aa, 1) == 0:
            raise Error("flowsom ABI: a map needs the fitted codes")
        var codes = read_f32(_word(aa, 1), m * d)
        var has_meta = _word(aa, 3) != 0
        var meta = _i32(_word(aa, 3), m if has_meta else 0)
        fitted = flowsom_map(ops, x, codes, imp, meta, n, d, m, _word(pp, 6), has_imp, has_meta, x_slot,
                             _word(aa, 5))  # address 5: a map's int32 answer slot (lane w1132b; 0: home)
    else:
        if xdim < 1 or ydim < 1 or xdim * ydim != m:
            raise Error("flowsom ABI: invalid grid")
        var codes0 = List[Float32]()
        if _word(pp, 9) == FLOWSOM_INIT_GIVEN:
            if _word(aa, 1) == 0:
                raise Error("flowsom ABI: init GIVEN needs the codes")
            codes0 = read_f32(_word(aa, 1), m * d)
        var p = SomParams(n, d, xdim, ydim, _word(pp, 4), _word(pp, 5), _word(pp, 6), _word(pp, 7) != 0,
                          _word(pp, 8) != 0, _word(pp, 9), UInt64(_word(pp, 10)),
                          _word(pp, 11) != 0 or operation == FLOWSOM_FIT, has_imp, _real(ff, 0), _real(ff, 1),
                          _real(ff, 2), _real(ff, 3), _word(aa, 5))  # address 5: store_history (lane w530-t11b)
        if p.rlen < 1 or p.mst < 1:
            raise Error("flowsom ABI: rlen and mst must be positive")
        if operation == FLOWSOM_SOM:
            fitted = flowsom_som(ops, x, codes0, imp, p, x_slot)
        else:
            var q = MetaParams(_word(pp, 12), _word(pp, 13), _word(pp, 14), _word(pp, 15), _word(pp, 16),
                               UInt64(_word(pp, 10)))
            if (m < 2 or q.n_clusters < 1 or q.n_clusters > m or q.ms < 2 or q.ms > m or q.k_inner < 1
                    or q.k_inner > q.ms or q.reps < 1):
                raise Error("flowsom ABI: invalid metaclustering sizes")
            fitted = flowsom_fit(ops, x, codes0, imp, p, q, x_slot)
    fitted.labels_there = Int(ops.left())
    dst[] = fitted^
    _ = x^
    _ = imp^
