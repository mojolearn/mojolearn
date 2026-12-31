# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random survival forest on the host column (lane nf-portfolio-rsf, 2026-12-01): operations 2 (fit) and 3
(predict) of "mojolearn.survx_rsf.v3". HOST ONLY: no DeviceContext, no kernel.

FIT. The trees are grown by the random forest's host builder (ensemble/host/rf_oracle.mojo `rf_host_fit`, the CPU
column of the device builder, node for node), as a classification forest over the time-slot codes with the
criterion RSF_HOST_LOGRANK: its log-rank branch (survx/registration/rf_oracle_logrank.patch, applied by the
integrator) calls `rsf_host_logrank_gain`, the same statistic body the device objective calls. The leaves' curves
are `rsf_leaf_curves` (F4) over chunks of nodes on the host pool.

PREDICT. Chunks of rows on the host pool, each row `rsf_predict_row` (F5, F6) with its task's scratch.
The task count decides WHICH THREAD runs a node or a row, never what it computes.
"""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from ensemble.host.rf_oracle import rf_host_fit, RfHostParams, host_sampled_rows, n_sampled_rows_host
from ensemble.host.oob import rf_host_oob_rows
from ensemble.rsf_body import RF32, RI32, rsf_leaf_curves, rsf_leaf_low, rsf_predict_row, rsf_leaf_risk, rsf_side_words
from survx.rsf_words import (
    FW_N, FW_D, FW_SLOTS, FW_TREES, FW_MAX_DEPTH, FW_MAX_LEAVES, FW_N_BINS, FW_MIN_LEAF, FW_MIN_SPLIT, FW_BOOTSTRAP,
    FW_SEED, FW_STREAMS, FW_BATCH, FW_NODE_BOUND, FW_TREE_START, FW_LOW, RSF_LOW_WORDS, FF_MAX_FEATURES, FF_MAX_SAMPLES, FF_MIN_IMPURITY, FI_NODES,
    PW_N, PW_D, PW_TREES, PW_SLOTS, PW_NODES, RSF_HOST_LOGRANK, OW_N, OW_D, OW_TREES, OW_SLOTS, OW_NODES, OW_SEED,
    OF_MAX_SAMPLES, PW_MISSING, OW_MISSING, RSF_INFINITY_REFUSAL,
)
from survx.rsf_words import RSF_PREDICT_INFINITY
from core.host_finite_scan import HOST_HELD_INFINITY, HOST_HELD_NAN, host_any_inf_f32, host_f32_held


def rsf_host_params(p: List[Int], f: List[Float64]) -> RfHostParams:
    """The host builder's parameters: survx/rsf_device.mojo `rsf_rf_params`'s values, word for word (the same
    Int32 and Float32 narrowings), with the log-rank criterion."""
    return RfHostParams(
        n_trees=Int(Int32(p[FW_TREES])),
        max_depth=Int(Int32(p[FW_MAX_DEPTH])),
        max_leaves=Int(Int32(p[FW_MAX_LEAVES])) if p[FW_MAX_LEAVES] > 0 else -1,
        max_features=Float32(f[FF_MAX_FEATURES]),
        max_n_bins=Int(Int32(p[FW_N_BINS])),
        min_samples_leaf=Int(Int32(p[FW_MIN_LEAF])),
        min_samples_split=Int(Int32(p[FW_MIN_SPLIT])),
        min_impurity_decrease=Float32(f[FF_MIN_IMPURITY]),
        bootstrap=p[FW_BOOTSTRAP] != 0,
        max_samples=Float32(f[FF_MAX_SAMPLES]),
        seed=UInt64(p[FW_SEED]),
        n_streams=Int(Int32(p[FW_STREAMS])),
        max_batch_size=Int(Int32(p[FW_BATCH])),
        criterion=RSF_HOST_LOGRANK,
        max_leaf_nodes=-1,
    )


def rsf_fit_host(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation 2 on the host. a: x, codes, offsets_out, colid_out, quesval_out, left_out, curves_out, info_out,
    rows_out. Answers 1 when X held a NaN (a missing value: survx/rsf_body.mojo F8; colid_out then holds the MISSING model's
    words), else 0."""
    var n = p[FW_N]
    var d = p[FW_D]
    var slots = p[FW_SLOTS]
    var n_trees = p[FW_TREES]
    var bound = p[FW_NODE_BOUND]
    var xr = RF32(unsafe_from_address=a[0])
    # the builder reads X column-major: one task per chunk of columns
    var xcol = List[Float32](length=n * d, fill=Float32(0))
    var xc = RF32(unsafe_from_address=Int(xcol.unsafe_ptr()))
    var ctasks = host_predict_task_count_work(d, n * d)
    var cchunk = ceildiv(d, ctasks)
    # one flag per task: a NaN seen (the device column's `device_has_nan_f32`), made during the transpose
    var nan_seen = List[Int32](length=ctasks, fill=Int32(0))
    var np_ = RI32(unsafe_from_address=Int(nan_seen.unsafe_ptr()))

    def transpose(u: Int) {imm xr, imm xc, imm n, imm d, imm cchunk, imm np_}:
        for c in range(u * cchunk, min(d, (u + 1) * cchunk)):  # native data loop (this task's columns)
            for r in range(n):  # native data loop (one column's rows)
                var v = xr[unsafe_offset=r * d + c]
                xc[unsafe_offset=c * n + r] = v
                if v != v:
                    np_[unsafe_offset=u] = Int32(1)

    host_parallelize(transpose, ctasks)
    var missing = False
    for u in range(ctasks):  # small-loop(tasks: at most the core count)
        if nan_seen[u] != Int32(0):
            missing = True
    if missing and host_any_inf_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[0]), n * d):
        # one more pass, of an X that holds a NaN alone; the device column refuses it in the same words
        raise Error(RSF_INFINITY_REFUSAL)
    var labels = List[Int32](length=n, fill=Int32(0))
    unsafe_memcpy(dest=labels.unsafe_ptr(), src=RI32(unsafe_from_address=a[1]), count=n)
    # the builder takes X by value: hand it over by swap (no copy; `xcol^` here is refused as "used later")
    var x_owned = List[Float32]()
    swap(x_owned, xcol)
    var forest = rf_host_fit(x_owned^, labels, List[Float32](), n, d, 2 * slots, True, rsf_host_params(p, f),
                             Float32(1), tree_start=p[FW_TREE_START], notices_to_stderr=False)
    var total = len(forest.colid)
    if total > n_trees * bound:
        raise Error("RuntimeError: mojolearn.survx.RandomSurvivalForest.fit: the forest holds " + String(total)
                    + " nodes, above the bound " + String(n_trees * bound))
    var offsets = RI32(unsafe_from_address=a[2])
    var colid = RI32(unsafe_from_address=a[3])
    var quesval = RF32(unsafe_from_address=a[4])
    var left = RI32(unsafe_from_address=a[5])
    var rows = RI32(unsafe_from_address=a[8])
    # RfHostForest.offsets is n_trees + 1 words, the start of every tree then the total (ensemble/host/rf_oracle.mojo
    # appends 0, then each tree's end): word t + 1 is tree t's end. Reading word t wrote the starts shifted by one, so
    # offsets[n_trees] was the last tree's start, not the node count (survx_rsf_check: "rsf fit: node count 61").
    for t in range(n_trees + 1):  # driver-loop: over the fitted trees' boundaries
        offsets[unsafe_offset=t] = forest.offsets[t]
    for k in range(total):  # driver-loop: over the forest's nodes (structure copies)
        colid[unsafe_offset=k] = forest.colid[k]
        quesval[unsafe_offset=k] = forest.quesval[k]
        left[unsafe_offset=k] = forest.left_child[k]
    if missing:
        rsf_side_words(colid, left, forest.missing_left, d)
    else:
        # the builder's own counts, one block copy a fit: a forest's curves are ratios, which hold no count
        unsafe_memcpy(dest=rows, src=forest.counts.unsafe_ptr(), count=total)
    var w = 2 * slots
    var shares = RF32(unsafe_from_address=Int(forest.leaves.unsafe_ptr()))
    var curves = RF32(unsafe_from_address=a[6])
    var ntasks = host_predict_task_count_work(total, total * w)
    var nchunk = ceildiv(max(total, 1), ntasks)

    def leaf_task(u: Int) {imm shares, imm curves, imm left, imm total, imm w, imm slots, imm nchunk}:
        for t in range(u * nchunk, min(total, (u + 1) * nchunk)):  # native data loop (this task's nodes: F4)
            if Int(left[unsafe_offset=t]) == -1:
                rsf_leaf_curves(shares.unsafe_offset(t * w), curves.unsafe_offset(t * w), slots)
            else:
                for k in range(w):  # small-loop(over one node's curve words)
                    curves[unsafe_offset=t * w + k] = Float32(0)

    def low_task(u: Int) {imm shares, imm curves, imm left, imm total, imm w, imm slots, imm nchunk}:
        var ws = List[Float32](length=w, fill=Float32(0))  # one node's curves
        var wp = RF32(unsafe_from_address=Int(ws.unsafe_ptr()))
        for t in range(u * nchunk, min(total, (u + 1) * nchunk)):  # native data loop (this task's nodes: low_memory)
            rsf_leaf_low(shares.unsafe_offset(t * w), wp, curves.unsafe_offset(t * RSF_LOW_WORDS), slots,
                         Int(left[unsafe_offset=t]) == -1)
        _ = ws^

    if p[FW_LOW] != 0:
        host_parallelize(low_task, ntasks)
    else:
        host_parallelize(leaf_task, ntasks)
    RF32(unsafe_from_address=a[7])[unsafe_offset=FI_NODES] = Float32(total)
    _ = forest^
    return 1 if missing else 0


def rsf_predict_host(a: List[Int], p: List[Int]) raises -> Int:
    """Operation 3 on the host. a: x, offsets, colid, quesval, left, curves, chf_out, surv_out, risk_out. The walk's
    form is chosen here once a call: PW_MISSING 1 the missing one; 0 the plain one, for an x that one pass across the
    cores finds finite (an infinity is refused; 1 is answered for a NaN, with nothing walked)."""
    if p[PW_MISSING] != 0:
        _predict_rows[True](a, p)
        return 0
    var held = host_f32_held(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[0]), p[PW_N] * p[PW_D])
    if held == HOST_HELD_INFINITY:
        raise Error(RSF_PREDICT_INFINITY)
    if held == HOST_HELD_NAN:
        return 1
    _predict_rows[False](a, p)
    return 0


def _predict_rows[MISSING: Bool](a: List[Int], p: List[Int]) raises:
    """The rows over the host workers, each by `rsf_predict_row[MISSING]`."""
    var n = p[PW_N]
    var d = p[PW_D]
    var n_trees = p[PW_TREES]
    var slots = p[PW_SLOTS]
    var nodes = p[PW_NODES]
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]
    var a6 = a[6]
    var a7 = a[7]
    var a8 = a[8]
    var tasks = host_predict_task_count_work(n, n * n_trees * max(slots, 1))
    var chunk = ceildiv(n, tasks)

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm a8, imm d, imm n_trees,
                      imm slots, imm chunk, imm n}:
        var ws = List[Float32](length=2 * slots, fill=Float32(0))
        var wp = RF32(unsafe_from_address=Int(ws.unsafe_ptr()))
        for r in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's rows)
            rsf_predict_row[MISSING](r, RF32(unsafe_from_address=a0), d, RI32(unsafe_from_address=a1),
                            RI32(unsafe_from_address=a2), RF32(unsafe_from_address=a3), RI32(unsafe_from_address=a4),
                            RF32(unsafe_from_address=a5), n_trees, slots, RF32(unsafe_from_address=a6),
                            RF32(unsafe_from_address=a7), RF32(unsafe_from_address=a8), wp)
        _ = ws^

    host_parallelize(task, tasks)
    _ = nodes


def rsf_oob_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 6 on the host (task T17). a: x, offsets, colid, quesval, left, curves, pred_out (float64 n),
    counts_out (int32 n). The host column of `rsf_oob_device` (the random forest's host out-of-bag pass,
    ensemble/host/oob.mojo `rf_host_oob`): each tree's in-bag marks from the host builder's own draw
    (`host_sampled_rows` with the fit's seed and row count `n_sampled_rows_host`, bit-identical to the device draw),
    split over the host workers by tree; each leaf's risk (F7) over chunks of nodes; then `rf_host_oob_rows` over
    row-major X with one output word per node (rows over the host workers, each row's mean in tree order)."""
    var n = p[OW_N]
    var d = p[OW_D]
    var n_trees = p[OW_TREES]
    var slots = p[OW_SLOTS]
    var nodes = p[OW_NODES]
    var seed = UInt64(p[OW_SEED])
    var sampled = n_sampled_rows_host(True, Float32(f[OF_MAX_SAMPLES]), n)
    var masks = List[UInt8](length=max(n_trees * n, 1), fill=UInt8(0))
    var mp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(masks.unsafe_ptr()))
    var ttasks = host_predict_task_count_work(n_trees, n_trees * sampled)
    var tchunk = ceildiv(n_trees, ttasks)

    def mark(u: Int) {imm mp, imm tchunk, imm n_trees, imm n, imm sampled, imm seed}:
        for tree in range(u * tchunk, min(n_trees, (u + 1) * tchunk)):  # native data loop (this task's trees)
            try:
                var draw = host_sampled_rows(seed, tree, True, n, sampled)
                for i in range(len(draw)):  # native data loop (one tree's draw)
                    mp[unsafe_offset=tree * n + Int(draw[i])] = UInt8(1)
            except:
                pass  # an unweighted bootstrap draw of `sampled` >= 1 rows does not raise

    host_parallelize(mark, ttasks)
    var risk = List[Float32](length=max(nodes, 1), fill=Float32(0))
    var rp = RF32(unsafe_from_address=Int(risk.unsafe_ptr()))
    var curves = RF32(unsafe_from_address=a[5])
    var left = RI32(unsafe_from_address=a[4])
    var w = 2 * slots
    var ntasks = host_predict_task_count_work(nodes, nodes * slots)
    var nchunk = ceildiv(max(nodes, 1), ntasks)

    def leaf_risk(u: Int) {imm rp, imm curves, imm left, imm nodes, imm w, imm slots, imm nchunk}:
        for t in range(u * nchunk, min(nodes, (u + 1) * nchunk)):  # native data loop (this task's nodes: F7)
            if Int(left[unsafe_offset=t]) == -1:
                rp[unsafe_offset=t] = rsf_leaf_risk(curves.unsafe_offset(t * w), slots)

    host_parallelize(leaf_risk, ntasks)
    if p[OW_MISSING] != 0:
        rf_host_oob_rows[True](a[1], a[2], a[3], a[4], Int(risk.unsafe_ptr()), n_trees, 1, Int(masks.unsafe_ptr()),
                               a[0], True, n, d, a[6], a[7])
    else:
        rf_host_oob_rows[False](a[1], a[2], a[3], a[4], Int(risk.unsafe_ptr()), n_trees, 1, Int(masks.unsafe_ptr()),
                                a[0], True, n, d, a[6], a[7])
    _ = len(masks)
    _ = len(risk)
