# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One native execution owner shared by typed requests and legacy boundaries.

All promoted and optional pointer routes retain their original order and
defaults. Python admission and output packing stay outside this function.
"""
from core.hostptr import f32_ptr, read_f32
from core.device_scan import device_first_nonfinite
from x_cluster.device_ops import DeviceOps
from x_cluster.bisect import IDN_BISECT_DEVICE_CENTER
# x_cluster/bisect_fast.mojo is fast-only: only its gate is read here; `bisect_entry_ptr` is imported inside
# `comptime if BISECT_FAST_ZEROCOPY` in cluster_device_execute
from x_cluster.bisect_fast_gate import BISECT_FAST_ZEROCOPY
from x_cluster.entries import (
    ENTRY_BISECT, ENTRY_MINIBATCH, ENTRY_MEANSHIFT, ENTRY_OPTICS, ENTRY_AFFINITY, bisect_entry, run_entry,
    meanshift_entry, optics_entry, affinity_entry, ENTRY_BGMM, ENTRY_BGMM_SCORE, bgmm_entry, bgmm_score_entry,
    ENTRY_MINIBATCH_PARTIAL, minibatch_partial_entry,
)
from x_cluster.minibatch_ptr import (
    MBK_DEVSCAN_ANY, MBK_IDN_RESIDENT, MBK_NONFINITE_MSG, MBK_ZEROCOPY,
    minibatch_entry_ptr_idn,
)
# `minibatch_entry_ptr` (x_cluster/minibatch_ptr_fast.mojo, fast-only) is imported inside `comptime if MBK_ZEROCOPY`
from x_cluster.out import ClusterOut


def cluster_fold_entry(which: Int) -> Bool:
    """The entries whose X is read only as a float slot of the ops (lane vdf-scope-cluster6, with BisectingKMeans
    and MiniBatchKMeans before it): MeanShift (the bandwidth estimate, the seeds as device copies), OPTICS and
    AffinityPropagation (its exemplar rows gathered on the device); BayesianGaussianMixture's fit and score (lane
    vdf-scope-cluster7: its k-means and k-means++ initialisations read the one slot, `kmeans_slot` /
    `greedy_kmeans_pp_indices_slot`). The agglomerative, nearest and distances entries keep
    host X (the spectral assignment reads a slot by its own column, spectral_assignment_device.mojo)."""
    return (which == ENTRY_MEANSHIFT or which == ENTRY_OPTICS or which == ENTRY_AFFINITY or which == ENTRY_BGMM
            or which == ENTRY_BGMM_SCORE)


def _fold_execute(which: Int, source: Int, count: Int, auxiliary: Int, auxiliary_count: Int,
                  ints: List[Int], floats: List[Float64], labels_there: Int) raises -> ClusterOut:
    """THE FOLD X WORD (core/fold_x_device.mojo): a negative `source` names a model-selection fold's x_prep store
    slot (core/member_fold_x.mojo). X goes into a float slot of the ops by one device copy (`put_addr`) and the
    entry reads that slot; the auxiliary block (seeds, preferences) stays host words. Same words, same kernels,
    same order as the host List's upload: no bit moves."""
    if not cluster_fold_entry(which):
        raise Error("x_cluster: entry " + String(which) + " reads host X words (no fold X word)")
    var a = read_f32(auxiliary, auxiliary_count) if auxiliary_count > 0 else List[Float32]()
    var ops = DeviceOps()
    var xs = ops.put_addr(source, count)
    var holder = List[Float32](length=1, fill=Float32(0))
    ops.leave_to(labels_there)
    var result: ClusterOut
    if which == ENTRY_MEANSHIFT:
        result = meanshift_entry(ops, holder, a, ints, floats, xs)
    elif which == ENTRY_OPTICS:
        result = optics_entry(ops, holder, ints, floats, xs, a)  # lane w749b: `a` a tree word's k-NN distances
    elif which == ENTRY_BGMM:
        result = bgmm_entry(ops, holder, a, ints, floats, xs)
    elif which == ENTRY_BGMM_SCORE:
        result = bgmm_score_entry(ops, holder, a, ints, xs)
    else:
        result = affinity_entry(ops, holder, a, ints, floats, xs)
    result.labels_there = Int(ops.left())
    _ = ops^
    _ = holder^
    _ = a^
    return result^


def _optics_handed(source: Int, count: Int, knn_word: Int, knn_words: Int, ints: List[Int],
                   floats: List[Float64], labels_there: Int) raises -> ClusterOut:
    """OPTICS' FIT WITH A TREE'S k-NN DISTANCES LEFT ON THE DEVICE (lane w997; OPEN_WORK E2 (1)). `knn_word` is THE
    FOLD X WORD of the slot the tree wrote them in (core/fold_x_device.mojo; rows x min_samples float32 words,
    `knn_words` of them), which the member owns and frees after this returns. They go into a float slot of the ops by
    ONE DEVICE COPY (`put_addr`, waited before it returns: the member's slot is not read after this call), where
    before they came down into a list, were copied into a second list here (`read_f32`) and went up again. X goes
    into its float slot the same way: a fold's or a hand-off's slot by a device copy, host words straight from the
    caller's memory (`put_addr`, as BisectingKMeans' fit takes them: the same words in the same order as the list's
    upload, so no bit moves). The entry then reads both slots (`optics_entry` `x_slot`, `knn_slot`)."""
    var ops = DeviceOps()
    var xs = ops.put_addr(source, count)
    var ks = ops.put_addr(knn_word, knn_words)
    var holder = List[Float32](length=1, fill=Float32(0))
    var none = List[Float32]()
    ops.leave_to(labels_there)
    var result = optics_entry(ops, holder, ints, floats, xs, none, ks)
    result.labels_there = Int(ops.left())
    _ = ops^
    _ = holder^
    return result^


def _weights_word(auxiliary: Int, auxiliary_count: Int, head: Int, weighted: Bool, ints: List[Int], at: Int) raises -> Int:
    """The address word of a MiniBatchKMeans request's sample weights: its own word ints[at], or, when that is 0, the
    words of the auxiliary block after its first `head`. The block must hold what is read of it."""
    var given = ints[at] if len(ints) > at else 0
    if auxiliary_count < head + (ints[0] if weighted and given == 0 else 0):
        raise Error("x_cluster: a MiniBatchKMeans request's init and sample_weight words end early")
    return given if given != 0 else auxiliary + 4 * head


def cluster_device_execute(which: Int, source: Int, count: Int, auxiliary: Int,
                           auxiliary_count: Int, ints: List[Int], floats: List[Float64],
                           labels_there: Int = 0) raises -> ClusterOut:
    # `labels_there` (lane w1149): below 0 the hand-off slot a fit_predict's labels are left in (`ClusterOps.leave_to`); the
    # answer's own `labels_there` says whether they were: not by the two Apple `fast` routes that read a host X, nor by a
    # fit that ends before it has labels on the device (an AffinityPropagation of equal similarities).
    # Same route sequence as the original x_cluster_call binding. Keep tuned
    # kernels behind their existing switches, including both rollback paths.
    # A negative `source` is THE FOLD X WORD (a model-selection fold's x_prep store slot, core/member_fold_x.mojo):
    # the Apple zero-copy routes read host pointers, so a fold word skips them and takes the slot forms below
    # (lane vdf2-tail), which read X only as a device slot in every mode.
    comptime if MBK_ZEROCOPY:
        from x_cluster.minibatch_ptr_fast import minibatch_entry_ptr
        if which == ENTRY_MINIBATCH and count > 0 and source >= 0:
            var a0 = read_f32(auxiliary, auxiliary_count) if auxiliary_count > 0 else List[Float32]()
            var xp = f32_ptr(source)
            var res0 = ClusterOut()
            var took = False
            var ops0 = DeviceOps()
            took = minibatch_entry_ptr(ops0, xp, count, a0, ints, floats, res0)
            _ = ops0^
            _ = a0^
            if took:
                return res0^
    comptime if BISECT_FAST_ZEROCOPY:
        from x_cluster.bisect_fast import bisect_entry_ptr
        if which == ENTRY_BISECT and count > 0 and source >= 0:
            var xp1 = f32_ptr(source)
            var res1 = ClusterOut()
            var took1 = False
            var ops1 = DeviceOps()
            took1 = bisect_entry_ptr(ops1, xp1, count, auxiliary_count > 0, ints, floats, res1)
            _ = ops1^
            if took1:
                return res1^
    # The resident MiniBatchKMeans fit: the IDENTICAL default for every X, and in a `fast` build the slot form of a
    # fold word (lane vdf2-tail: `minibatch_fit(xs_res=)` is mode-generic; the fold's rows are copied device to
    # device into its slot, so a fast fold fit reads X nowhere on the host). The auxiliary words are the init centers,
    # read here, then the sample weights, which go from the caller's memory into a slot (lane w1011: both were copied
    # into a list first, and a weighted fit then took the copying path below, X included).
    if which == ENTRY_MINIBATCH and count > 0 and (MBK_IDN_RESIDENT or source < 0):
        var starts = ints[2] * ints[1] if ints[8] != 0 else 0
        var weights = _weights_word(auxiliary, auxiliary_count, starts, len(ints) > 11 and ints[11] != 0, ints, 15)
        var a2 = read_f32(auxiliary, starts) if starts > 0 else List[Float32]()
        var xp2 = f32_ptr(source)
        var res2 = ClusterOut()
        var took2 = False
        var ops2 = DeviceOps()
        ops2.leave_to(labels_there)
        took2 = minibatch_entry_ptr_idn(ops2, xp2, count, a2, ints, floats, res2, weights)
        res2.labels_there = Int(ops2.left())
        _ = ops2^
        _ = a2^
        if took2:
            return res2^
    # A partial_fit step in every mode (audit w1011a): X and the weights go from the caller's memory, or from a slot, into
    # slots of the ops, never into a list; the auxiliary words read here are the centers and the counts
    if which == ENTRY_MINIBATCH_PARTIAL and count > 0:
        var first = ints[3] != 0
        var head = (ints[2] * ints[1] if not first or ints[4] == 2 else 0) + (0 if first else ints[2])
        var weights = _weights_word(auxiliary, auxiliary_count, head, ints[10] != 0, ints, 11)
        var ap = read_f32(auxiliary, head) if head > 0 else List[Float32]()
        var opsp = DeviceOps()
        var xsp = opsp.put_addr(source, count)
        var wsp = opsp.put_addr(weights, ints[0]) if ints[10] != 0 else -1
        var holder = List[Float32]()
        var resp = minibatch_partial_entry(opsp, holder, ap, ints, floats, xsp, wsp)
        _ = opsp^
        _ = holder^
        _ = ap^
        return resp^
    # The slot form of BisectingKMeans.fit: the IDENTICAL default for every X, and in a `fast` build for a fold
    # word (lane vdf2-tail): `bisect_fit(x_slot=)` then centers on the device (`ops.center_cols`) and every read of
    # X is of the slot. A fast build's host words keep the host centering below.
    if which == ENTRY_BISECT and count > 0 and (IDN_BISECT_DEVICE_CENTER or source < 0):
        # fx-board-preprocess (2026-11-19): BisectingKMeans.fit under
        # IDENTICAL reads X only as its device slot (bisect_fit centers,
        # gathers and scores on the device), so X goes up straight from the
        # caller's words (`put_addr`, synchronised before it returns; the
        # door keeps X alive through the call) and is not copied into a host
        # List first. That copy was one serial memcpy of all n * d words into
        # new memory (a page fault per 4 KiB) made only to be uploaded: on
        # the L40S board job of d3549c756b a 1,000,000 x 220 fit took 291,129
        # faults and 529 ms of system time in a 1,009 ms call. The same
        # words reach the same kernels in the same order: no bit moves.
        # bisect_predict_entry took the same step on 2026-11-17 (lane
        # fb2-neighbors). FAST keeps its own routes above and below for host words.
        # The sample weights the same way (lane w1132c): from the caller's words, or from a slot (a negative `auxiliary`),
        # into a slot of the ops, never into a list.
        var aw = List[Float32]()
        var opsb = DeviceOps()
        var xsb = opsb.put_addr(source, count)
        var wsb = opsb.put_addr(auxiliary, auxiliary_count) if auxiliary_count > 0 else -1
        var holder = List[Float32](length=1, fill=Float32(0))
        opsb.leave_to(labels_there)
        var resb = bisect_entry(opsb, holder, aw, ints, floats, xsb, wsb)
        resb.labels_there = Int(opsb.left())
        _ = opsb^
        _ = holder^
        _ = aw^
        return resb^
    # lane w997 (OPEN_WORK E2 (1)): OPTICS under a tree word on a GPU library is given its k-NN distances as THE FOLD X
    # WORD of a slot the tree left them in (below 0), never as host words; one compare for every other call
    if which == ENTRY_OPTICS and auxiliary < 0 and auxiliary_count > 0 and count > 0:
        return _optics_handed(source, count, auxiliary, auxiliary_count, ints, floats, labels_there)
    if source < 0 and count > 0:
        return _fold_execute(which, source, count, auxiliary, auxiliary_count, ints, floats, labels_there)
    var x = read_f32(source, count) if count > 0 else List[Float32]()
    var a = read_f32(auxiliary, auxiliary_count) if auxiliary_count > 0 else List[Float32]()
    var scan_dev = False
    comptime if MBK_DEVSCAN_ANY:
        scan_dev = which == ENTRY_MINIBATCH and len(ints) > 12 and ints[12] != 0 and count > 0
    var result = ClusterOut()
    var bad = False
    var ops = DeviceOps()
    if scan_dev:
        var xd = ops.ctx.enqueue_create_buffer[DType.float32](count)
        ops.ctx.enqueue_copy(dst_buf=xd, src_ptr=x.unsafe_ptr())
        bad = device_first_nonfinite(ops.ctx, xd, count) >= 0
        _ = xd^
    if not bad:
        ops.leave_to(labels_there)
        result = run_entry(ops, which, x, a, ints, floats)
        result.labels_there = Int(ops.left())
    _ = ops^
    _ = x^
    _ = a^
    if bad:
        raise Error(MBK_NONFINITE_MSG)
    return result^
