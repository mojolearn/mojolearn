# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random survival forest on the host column (lane nf-portfolio-rsf, 2026-12-01): operations 2 (fit) and 3
(predict) of "mojolearn.survx_rsf.v1". HOST ONLY: no DeviceContext, no kernel.

FIT. The trees are grown by the random forest's host builder (ensemble/host/rf_oracle.mojo `rf_host_fit`, the CPU
column of the device builder, node for node), as a classification forest over the time-slot codes with the
criterion RSF_HOST_LOGRANK: its log-rank branch (survx/registration/rf_oracle_logrank.patch, applied by the
integrator) calls `rsf_host_logrank_gain`, the same statistic body the device objective calls. The leaves' curves
are `rsf_leaf_curves` (F4) over chunks of nodes on the host pool.

PREDICT. Chunks of rows on the host pool, each row `rsf_predict_row` (F5, F6) with its task's scratch.
The task count decides WHICH THREAD runs a node or a row, never what it computes.
"""
from std.math import ceildiv
from std.sys.compile import is_defined
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from ensemble.host.rf_oracle import rf_host_fit, RfHostParams
from ensemble.rsf_body import RF32, RI32, rsf_leaf_curves, rsf_predict_row
from survx.rsf_words import (
    FW_N, FW_D, FW_SLOTS, FW_TREES, FW_MAX_DEPTH, FW_MAX_LEAVES, FW_N_BINS, FW_MIN_LEAF, FW_MIN_SPLIT, FW_BOOTSTRAP,
    FW_SEED, FW_STREAMS, FW_BATCH, FW_NODE_BOUND, FF_MAX_FEATURES, FF_MAX_SAMPLES, FF_MIN_IMPURITY, FI_NODES,
    PW_N, PW_D, PW_TREES, PW_SLOTS, PW_NODES, RSF_HOST_LOGRANK,
)

#: Whether this binary was built with `-D MOJOLEARN_HOST_SABOTAGE=1` (the host binding's read-back probe).
comptime RSF_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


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


def rsf_fit_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2 on the host. a: x, codes, offsets_out, colid_out, quesval_out, left_out, curves_out, info_out."""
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
    # one flag per task: the NaN refusal (the device column's `device_has_nan_f32`), made during the transpose
    var nan_seen = List[Int32](length=ctasks, fill=Int32(0))
    var np_ = RI32(unsafe_from_address=Int(nan_seen.unsafe_ptr()))

    def transpose(u: Int) {imm xr, imm xc, imm n, imm d, imm cchunk, imm np_}:
        for c in range(u * cchunk, min(d, (u + 1) * cchunk)):  # native data loop (this task's columns)
            for r in range(n):  # native data loop (one column's rows)
                var v = xr[r * d + c]
                xc[c * n + r] = v
                if v != v:
                    np_[u] = Int32(1)

    host_parallelize(transpose, ctasks)
    for u in range(ctasks):  # small-loop(tasks: at most the core count)
        if nan_seen[u] != Int32(0):
            raise Error("ValueError: mojolearn.survx.RandomSurvivalForest.fit: X contains NaN")
    var labels = List[Int32](length=n, fill=Int32(0))
    unsafe_memcpy(dest=labels.unsafe_ptr(), src=RI32(unsafe_from_address=a[1]), count=n)
    # the builder takes X by value: hand it over by swap (no copy; `xcol^` here is refused as "used later")
    var x_owned = List[Float32]()
    swap(x_owned, xcol)
    var forest = rf_host_fit(x_owned^, labels, List[Float32](), n, d, 2 * slots, True, rsf_host_params(p, f),
                             Float32(1), notices_to_stderr=False)
    var total = len(forest.colid)
    if total > n_trees * bound:
        raise Error("RuntimeError: mojolearn.survx.RandomSurvivalForest.fit: the forest holds " + String(total)
                    + " nodes, above the bound " + String(n_trees * bound))
    var offsets = RI32(unsafe_from_address=a[2])
    var colid = RI32(unsafe_from_address=a[3])
    var quesval = RF32(unsafe_from_address=a[4])
    var left = RI32(unsafe_from_address=a[5])
    # RfHostForest.offsets is n_trees + 1 words, the start of every tree then the total (ensemble/host/rf_oracle.mojo
    # appends 0, then each tree's end): word t + 1 is tree t's end. Reading word t wrote the starts shifted by one, so
    # offsets[n_trees] was the last tree's start, not the node count (survx_rsf_check: "rsf fit: node count 61").
    for t in range(n_trees + 1):  # driver-loop: over the fitted trees' boundaries
        offsets[t] = forest.offsets[t]
    for k in range(total):  # driver-loop: over the forest's nodes (structure copies)
        colid[k] = forest.colid[k]
        quesval[k] = forest.quesval[k]
        left[k] = forest.left_child[k]
    var w = 2 * slots
    var shares = RF32(unsafe_from_address=Int(forest.leaves.unsafe_ptr()))
    var curves = RF32(unsafe_from_address=a[6])
    var ntasks = host_predict_task_count_work(total, total * w)
    var nchunk = ceildiv(max(total, 1), ntasks)

    def leaf_task(u: Int) {imm shares, imm curves, imm left, imm total, imm w, imm slots, imm nchunk}:
        for t in range(u * nchunk, min(total, (u + 1) * nchunk)):  # native data loop (this task's nodes: F4)
            if Int(left[t]) == -1:
                rsf_leaf_curves(shares + t * w, curves + t * w, slots)
            else:
                for k in range(w):  # small-loop(over one node's curve words)
                    curves[t * w + k] = Float32(0)

    host_parallelize(leaf_task, ntasks)
    RF32(unsafe_from_address=a[7])[FI_NODES] = Float32(total)
    _ = forest^


def rsf_predict_host(a: List[Int], p: List[Int]) raises:
    """Operation 3 on the host. a: x, offsets, colid, quesval, left, curves, chf_out, surv_out, risk_out."""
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
            rsf_predict_row(r, RF32(unsafe_from_address=a0), d, RI32(unsafe_from_address=a1),
                            RI32(unsafe_from_address=a2), RF32(unsafe_from_address=a3), RI32(unsafe_from_address=a4),
                            RF32(unsafe_from_address=a5), n_trees, slots, RF32(unsafe_from_address=a6),
                            RF32(unsafe_from_address=a7), RF32(unsafe_from_address=a8), wp)
        _ = ws^

    host_parallelize(task, tasks)
    _ = nodes
