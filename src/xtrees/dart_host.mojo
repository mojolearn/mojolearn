# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DART's boosting round on the host, for the CPU-only binding and the CPU
verification column (lane fam2-forests, 2026-10-04, `IDN_DART_DEVICE`):
xtrees/dart_units.mojo's units in xtrees/dart_device.mojo's stage order,
so the words are the GPU columns'
words (float32 state, the same chunked leaf-sum fold, the same pinned
float operations, the same counter draws). GPU installs never run this
file. The four entries take the device entries' arguments and are
registered under the same names by bindings/_mojolearn_x_trees_host.mojo,
so the Python glue takes `_boost_loop_device` on both columns.

A stage's rows (or chunks of rows) run across the host's cores: each unit
writes its own cells, and the one shared word, `bad`, only ever takes the
value 1, so the task count moves no bit."""
from xtrees.host_tasks import tasks_over
from xtrees.ops import stream_base, draw
from xtrees.dart_units import (
    IDN_DART_DEVICE, DART_CHUNK, F32P, I32P, I64P, U16P, dart_init_unit, dart_drop_unit, dart_row_unit,
    dart_apply_unit, dart_leaf_sum_chunk_unit, dart_newton_unit, dart_add_unit, U64P,
    dart_predict_unit,
)
from std.memory import bitcast
from xtrees.dart_handles import DartHandles
from core.host_finite_scan import host_all_finite_f32
from ensemble.nan_refusal import RF_NONFINITE_REFUSAL

#: The host twin exists exactly where the IDENTICAL device round does.
comptime DART_HOST = IDN_DART_DEVICE


@always_inline
def _hf(mut v: List[Float32]) -> F32P:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _hi(mut v: List[Int32]) -> I32P:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _hu16(mut v: List[UInt16]) -> U16P:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


struct DartHostSession(Movable):
    var n: Int
    var d: Int
    var k: Int
    var kind: Int
    var cap_iters: Int
    var node_cap: Int
    var n_chunks: Int
    var x_addr: Int
    var y: List[Float32]
    var score: List[Float32]
    var dsum: List[Float32]
    var target: List[Float32]
    var h: List[Float32]
    var nodes: List[UInt16]
    var values: List[Float32]
    var flags: List[Int32]
    var bad: List[Int32]
    var part: List[Float32]

    def __init__(
        out self, n: Int, d: Int, k: Int, kind: Int, cap_iters: Int, node_cap: Int, n_chunks: Int, x_addr: Int,
    ):
        self.n = n
        self.d = d
        self.k = k
        self.kind = kind
        self.cap_iters = cap_iters
        self.node_cap = node_cap
        self.n_chunks = n_chunks
        # X is read in place: the caller's array outlives the session (the
        # Python loop holds `Xa` until `x_trees_dart_close`).
        self.x_addr = x_addr
        self.y = List[Float32](length=n, fill=0.0)
        self.score = List[Float32](length=k * n, fill=0.0)
        self.dsum = List[Float32](length=k * n, fill=0.0)
        self.target = List[Float32](length=k * n, fill=0.0)
        self.h = List[Float32](length=k * n, fill=0.0)
        self.nodes = List[UInt16](length=cap_iters * k * n, fill=0)
        self.values = List[Float32](length=cap_iters * k * node_cap, fill=0.0)
        self.flags = List[Int32](length=cap_iters, fill=0)
        self.bad = List[Int32](length=1, fill=0)
        self.part = List[Float32](length=n_chunks * node_cap * 2, fill=0.0)


#: The open host DART sessions (xtrees/dart_handles.mojo: the table read
#: through its pointer after the lock, the id minted with the keep; lane
#: gd-dart-threads, 2026-11-25. V2 was `DartHostRegistry`, whose methods read
#: `next_id` and the list through `self`, possibly before the lock).
comptime DART_HOST_SESSIONS = DartHandles[
    DartHostSession, "MojolearnXTreesDartHostSessionsV4", 4, "x_trees dart: unknown or closed session handle"
]


def dart_open(
    x_addr: Int, y_addr: Int, inits_addr: Int, n: Int, d: Int, k: Int, kind: Int, cap_iters: Int, node_cap: Int,
) raises -> Int:
    """The device `dart_open` on host memory: y copied, the k x n score set
    to the class starts, the per-tree leaf index rows and leaf values
    allocated. Returns the handle."""
    comptime if DART_HOST:
        if n <= 0 or d <= 0 or k <= 0 or cap_iters <= 0 or node_cap <= 0 or node_cap > 65535:
            raise Error("x_trees dart_open: needs rows, features, classes, iterations and 1 <= node_cap <= 65535")
        # Lane a8c-device-x-linear-prep-rfe: the host column tests the X it
        # borrows for the session (the device open's scan of its upload);
        # the DART door's own scan before the round is deleted.
        if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x_addr), n * d):
            raise Error("x_trees dart_open: " + RF_NONFINITE_REFUSAL)
        var n_chunks = (n + DART_CHUNK - 1) // DART_CHUNK
        # filled before it is kept: no other thread sees it half made
        var sess = DartHostSession(n, d, k, kind, cap_iters, node_cap, n_chunks, x_addr)
        var ysrc = F32P(unsafe_from_address=y_addr)
        var yp = _hf(sess.y)
        for i in range(n):
            yp[unsafe_offset=i] = ysrc[unsafe_offset=i]
        var inits = F32P(unsafe_from_address=inits_addr)
        var sp = _hf(sess.score)
        for e in range(k * n):
            dart_init_unit(e, n, inits, sp)
        return DART_HOST_SESSIONS.add(sess^)
    else:
        raise Error("x_trees dart_open: built without the host DART round (MOJOLEARN_IDN_DART_DEVICE_OFF)")


def dart_step(
    id: Int, coef_addr: Int, thr_addr: Int, flags_out: Int, bad_out: Int, targets: List[Int], t: Int, seed: Int,
    stream: Int, skip_thr: Int,
) raises:
    """The device `dart_step`: drop flags of iterations 0 .. t, the dropped
    trees off the score, the gradients; the fit target of each class stays
    in the session's `target` plane (read there by the member fits, the host
    rf binding's `rf_regressor_fit_dart_export`), the flags and the bad word
    to the caller."""
    comptime if DART_HOST:
        var sess = DART_HOST_SESSIONS.lease(id)
        var n = sess[].n
        var k = sess[].k
        # box-run-2-dart-host (2026-10-05): cpu4-forest (820fd9928) moved the
        # device protocol to "targets stay in the session's target plane"
        # (xtrees/dart_device.mojo dart_step: `targets` must be empty) and the
        # Python loop now passes []; the host twin required len(targets) == k
        # and raised. Same protocol here: `targets` must be empty (kept in
        # the signature only), the K planes stay in this session for
        # `rf_regressor_fit_dart_export` (bindings/_mojolearn_rf_host.mojo).
        if t < 0 or t > sess[].cap_iters or len(targets) != 0:
            raise Error("x_trees dart_step: iteration count or targets out of range")
        var flags = _hi(sess[].flags)
        var coef = F32P(unsafe_from_address=coef_addr)
        if t > 0:
            var thr = I64P(unsafe_from_address=thr_addr)
            var base = stream_base(seed, stream)
            var skip = (draw(base, 0) >> 11) < UInt64(skip_thr)
            for e in range(t):
                dart_drop_unit(e, base, skip, thr, flags)
        var nodes = _hu16(sess[].nodes)
        var values = _hf(sess[].values)
        var y = _hf(sess[].y)
        var score = _hf(sess[].score)
        var dsum = _hf(sess[].dsum)
        var target = _hf(sess[].target)
        var h = _hf(sess[].h)
        var kind = Int32(sess[].kind)
        var node_cap = sess[].node_cap

        def _row(i: Int) {imm n, imm k, imm t, imm kind, imm node_cap, imm flags, imm coef, imm nodes, imm values, imm y,
                          imm score, imm dsum, imm target, imm h}:
            dart_row_unit(i, n, k, t, kind, node_cap, flags, coef, nodes, values, y, score, dsum, target, h)

        tasks_over(_row, n, k * (2 * t + 64))  # (a flag a tree and class; a row's exponentials)
        if t > 0:
            var fo = I32P(unsafe_from_address=flags_out)
            for e in range(t):
                fo[unsafe_offset=e] = flags[unsafe_offset=e]
        var bo = I32P(unsafe_from_address=bad_out)
        var bad = _hi(sess[].bad)
        bo[unsafe_offset=0] = bad[unsafe_offset=0]
        _ = sess^  # the rows above read its lists through their addresses
    else:
        raise Error("x_trees dart_step: built without the host DART round (MOJOLEARN_IDN_DART_DEVICE_OFF)")


def dart_add(
    id: Int, colid_addr: Int, quesval_addr: Int, left_addr: Int, values_out: Int, j: Int, c: Int, lo: Int,
    n_nodes: Int, shrink: Float64, factor: Float64, lam: Float64, l1: Float64, mds: Float64, rows_addr: Int, m: Int,
) raises:
    """The device `dart_add` for class c's new tree j: the leaf index row,
    the chunked leaf sums, the Newton leaf values (to values_out) and the
    score update. m > 0: the leaf sums over the bag rows rows_addr[0 .. m)
    only, chunked over the list positions in list order (the device's
    `dart_leaf_sum_rows_unit`; here one pass a chunk for every node,
    `dart_leaf_sum_chunk_unit`, the same sums in the same order)."""
    comptime if DART_HOST:
        var sess = DART_HOST_SESSIONS.lease(id)
        var n = sess[].n
        var k = sess[].k
        var d = sess[].d
        var node_cap = sess[].node_cap
        var n_chunks = sess[].n_chunks
        if j < 0 or j >= sess[].cap_iters * k or c < 0 or c >= k:
            raise Error("x_trees dart_add: tree or class index out of range")
        if n_nodes < 1 or n_nodes > node_cap or lo < 0:
            raise Error("x_trees dart_add: a tree with more nodes than 2 * num_leaves - 1")
        if m < 0 or m > n:
            raise Error("x_trees dart_add: bag row count out of range")
        var colid = I32P(unsafe_from_address=colid_addr + 4 * lo)
        var quesval = F32P(unsafe_from_address=quesval_addr + 4 * lo)
        var left = I32P(unsafe_from_address=left_addr + 4 * lo)
        var x = F32P(unsafe_from_address=sess[].x_addr)
        var nodes = _hu16(sess[].nodes)
        var bad = _hi(sess[].bad)
        var target = _hf(sess[].target)
        var h = _hf(sess[].h)
        var part = _hf(sess[].part)
        var values = _hf(sess[].values)
        var dsum = _hf(sess[].dsum)
        var score = _hf(sess[].score)
        var row_off = j * n
        var class_off = c * n
        var voff = j * node_cap

        def _apply(i: Int) {imm d, imm n_nodes, imm colid, imm quesval, imm left, imm x, imm row_off, imm nodes, imm bad}:
            dart_apply_unit(i, d, n_nodes, colid, quesval, left, x, row_off, nodes, bad)

        tasks_over(_apply, n, 64)  # (a walk of some levels a row)
        if m > 0:
            n_chunks = (m + DART_CHUNK - 1) // DART_CHUNK
            var rows = I32P(unsafe_from_address=rows_addr)

            def _bag(q: Int) {imm n, imm m, imm n_nodes, imm row_off, imm class_off, imm rows, imm nodes, imm target,
                              imm h, imm part, imm bad}:
                dart_leaf_sum_chunk_unit[True](q, n, m, n_nodes, row_off, class_off, rows, nodes, target, h, part, bad)

            tasks_over(_bag, n_chunks, 8 * DART_CHUNK)
        else:

            def _all(q: Int) {imm n, imm n_nodes, imm row_off, imm class_off, imm left, imm nodes, imm target, imm h,
                              imm part, imm bad}:
                dart_leaf_sum_chunk_unit[False](q, n, n, n_nodes, row_off, class_off, left, nodes, target, h, part, bad)

            tasks_over(_all, n_chunks, 8 * DART_CHUNK)
        for e in range(n_nodes):  # driver-loop: over one tree's nodes
            dart_newton_unit(e, n_nodes, n_chunks, part, Float32(lam), Float32(l1), Float32(mds), voff, values)
        var back = Float32(factor)
        var own = Float32(shrink)

        def _add(e: Int) {imm class_off, imm row_off, imm voff, imm back, imm own, imm nodes, imm values, imm dsum,
                          imm score}:
            dart_add_unit(e, class_off, row_off, voff, back, own, nodes, values, dsum, score)

        tasks_over(_add, n, 8)
        var vo = F32P(unsafe_from_address=values_out)
        for e in range(n_nodes):
            vo[unsafe_offset=e] = values[unsafe_offset=voff + e]
        _ = sess^  # the stages above read its lists through their addresses
    else:
        raise Error("x_trees dart_add: built without the host DART round (MOJOLEARN_IDN_DART_DEVICE_OFF)")


def dart_close(id: Int, bad_out: Int) raises:
    """Write the bad word and free the session."""
    comptime if DART_HOST:
        # out of the table first, then its bad word (one locked step, not a
        # lease and a retire)
        var gone = DART_HOST_SESSIONS.retire(id)
        var bo = I32P(unsafe_from_address=bad_out)
        bo[unsafe_offset=0] = gone[].bad[0]
        _ = gone^
    else:
        raise Error("x_trees dart_close: built without the host DART round (MOJOLEARN_IDN_DART_DEVICE_OFF)")


def dart_predict(
    x_addr: Int, colids: List[Int], quesvals: List[Int], lefts: List[Int], leaf_values: List[Int], sizes: List[Int],
    coefs: List[Float64], inits: List[Float64], out_addr: Int, n: Int, d: Int, k: Int,
) raises:
    """The device `dart_predict` on the host column (lane cpu2-l5-trees,
    registered on every host build): the forest concatenated in tree order,
    then `dart_predict_unit` over e = 0 .. k * n - 1 across the cores, so
    the float64 raw score is the device's word for word (soft binary64, the
    words of main's per-tree host adds under IDENTICAL)."""
    var nt = len(sizes)
    if n <= 0:
        return
    if (
        d <= 0 or k <= 0 or nt < 1 or len(colids) != nt or len(quesvals) != nt or len(lefts) != nt
        or len(leaf_values) != nt or len(coefs) != nt or len(inits) != k
    ):
        raise Error("x_trees dart_predict: needs features, classes, trees and one address per tree and class")
    var toff = List[Int32](length=nt + 1, fill=0)
    var total = 0
    for j in range(nt):
        if sizes[j] < 1:
            raise Error("x_trees dart_predict: empty tree")
        total += sizes[j]
        if total >= (1 << 31):
            raise Error("x_trees dart_predict: more than 2^31 forest nodes")
        toff[j + 1] = Int32(total)
    var colid = List[Int32](length=total, fill=0)
    var quesval = List[Float32](length=total, fill=0.0)
    var left = List[Int32](length=total, fill=0)
    var values = List[Float32](length=total, fill=0.0)
    for j in range(nt):
        var lo = Int(toff[j])
        var cs = I32P(unsafe_from_address=colids[j])
        var qs = F32P(unsafe_from_address=quesvals[j])
        var ls = I32P(unsafe_from_address=lefts[j])
        var vs = F32P(unsafe_from_address=leaf_values[j])
        for q in range(sizes[j]):
            colid[lo + q] = cs[unsafe_offset=q]
            quesval[lo + q] = qs[unsafe_offset=q]
            left[lo + q] = ls[unsafe_offset=q]
            values[lo + q] = vs[unsafe_offset=q]
    var cw = List[UInt64](length=nt, fill=0)
    for j in range(nt):
        cw[j] = bitcast[DType.uint64](coefs[j])
    var iw = List[UInt64](length=k, fill=0)
    for c in range(k):
        iw[c] = bitcast[DType.uint64](inits[c])
    var bad = List[Int32](length=1, fill=0)
    var x = F32P(unsafe_from_address=x_addr)
    var out = U64P(unsafe_from_address=out_addr)
    var tp = _hi(toff)
    var cp = _hi(colid)
    var qp = _hf(quesval)
    var lp = _hi(left)
    var vp = _hf(values)
    var cwp = cw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var iwp = iw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var bp = _hi(bad)

    def _score(e: Int) {imm n, imm d, imm k, imm nt, imm tp, imm cp, imm qp, imm lp, imm vp, imm cwp, imm iwp, imm x,
                        imm out, imm bp}:
        dart_predict_unit(e, n, d, k, nt, tp, cp, qp, lp, vp, cwp, iwp, x, out, bp)

    tasks_over(_score, k * n, 128 * (nt // k + 1))  # (a walk and a binary64 product and sum in integers a tree)
    # the lists live past the loop (their pointers were taken above)
    _ = toff^
    _ = colid^
    _ = quesval^
    _ = left^
    _ = values^
    _ = cw^
    _ = iw^
    if bad[0] != Int32(0):
        raise Error("x_trees dart_predict: a tree walk left its tree (child or column out of range)")
