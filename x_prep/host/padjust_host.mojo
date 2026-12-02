# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU column of the multiple-testing corrections (lane gpu-owed, 2026-12-02): SC_OP_PADJUST
(`false_discovery_control`) and SC_OP_MULTITEST (`multipletests`) of the x_prep scorecard table, run by
x_prep/host/scorecard_host.mojo's entry. The units are core/padjust_words.mojo's, the device kernels' bodies
(x_prep/padjust_device.mojo), split across the host cores; before, the same work ran in the door
(bindings/stats_tests_native_door.mojo) and device='gpu' was refused by name.

  SC_OP_PADJUST    below PADJ_SPLIT_SETS sets each set runs across the cores (core/padjust64.mojo ONE WIDE SET), from
                   it one serial set per task (core/padjust64.mojo `padjust_set`); the same words either way
  SC_OP_MULTITEST  the gather, the sort (core/host_sort64.mojo, the one parallel stable sort; the sorted words are
                   unique, so the device's radix sort gives the same sequence) and the scatter in chunks of
                   MT_CHUNK hypotheses across the cores; hommel's two passes one unit per mm and per position; the
                   step decisions one unit (serial by nature)
No accelerator import. No module state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_sort64 import host_sort_ids64
from core.d64_words import D64_ZERO, dadd, dv
from core.padjust64 import padjust_set, padjust_set_wide
from core.padjust_words import (
    PW, PB, MT_HOMMEL, MT_OK, mt_hommel_c_unit, mt_hommel_fold_unit, mt_sorted_words, pj_last_at,
)

#: below this many sets each set runs across the cores, from it one serial set per task (the door's former
#: _FDR_SPLIT_SETS, lane devices-gaps-a)
comptime PADJ_SPLIT_SETS = 8
#: hypotheses per task of multipletests' gather, sort placement and scatter
comptime MT_CHUNK = 16384

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def sc_padjust_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]):
    """SC_OP_PADJUST: a [src, dst] (float64, the input's layout), p [m, d, si, sc, method, cm bits]."""
    var m = p[0]
    var d = p[1]
    var si = p[2]
    var sc = p[3]
    var method = p[4]
    var cm = dv(UInt64(p[5]))
    var src = _F64P(unsafe_from_address=a[0])
    var dst = _F64P(unsafe_from_address=a[1])
    if d < PADJ_SPLIT_SETS:
        for c in range(d):  # driver-loop: over a few sets (below PADJ_SPLIT_SETS), each across the cores
            padjust_set_wide(src + c * sc, si, m, method, cm, dst + c * sc, si, False, False, dst, 0)
        return

    def task(c: Int) {imm src, imm dst, imm m, imm si, imm sc, imm method, imm cm}:
        padjust_set(src + c * sc, si, m, method, cm, dst + c * sc, si, False, False, dst, 0)

    host_parallelize(task, d)


def sc_multitest_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]):
    """SC_OP_MULTITEST: a [src (f64 m), corrected (f64 m, out), reject (u8 m, out), status (i64 1, out)],
    p [m, method, maxiter, flags (1 is_sorted, 2 returnsorted), alpha, cm, sidak level, bonferroni level (float64
    bits)]."""
    var m = p[0]
    var method = p[1]
    var maxiter = p[2]
    var is_sorted = (p[3] & 1) != 0
    var in_sorted = (p[3] & 3) != 0
    var src = PW(unsafe_from_address=a[0])
    var dst = PW(unsafe_from_address=a[1])
    var mask = PB(unsafe_from_address=a[2])
    var status = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[3])
    status[0] = Int64(MT_OK)
    if m < 1:
        return
    var chunks = (m + MT_CHUNK - 1) // MT_CHUNK
    var vals = List[UInt64](length=m, fill=0)
    var vp = PW(unsafe_from_address=Int(vals.unsafe_ptr()))

    def gather(c: Int) {imm m, imm src, imm vp}:
        for i in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, m)):  # the chunk's p-values, -0 read as +0
            vp[i] = dadd(src[i], D64_ZERO)

    host_parallelize(gather, chunks)
    var srt = List[UInt64](length=1 if is_sorted else m, fill=0)
    var sp = vp if is_sorted else PW(unsafe_from_address=Int(srt.unsafe_ptr()))
    var ids = List[Int]()
    if not is_sorted:
        ids = host_sort_ids64(_F64P(unsafe_from_address=Int(vp)), m)
        var idp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(ids.unsafe_ptr()))

        def place(c: Int) {imm m, imm vp, imm sp, imm idp}:
            for l in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, m)):  # the chunk's sorted positions
                sp[l] = vp[idp[l]]

        host_parallelize(place, chunks)
    var q = List[UInt64](length=m, fill=0)
    var qp = PW(unsafe_from_address=Int(q.unsafe_ptr()))
    var rej = List[UInt8](length=m, fill=0)
    var rp = PB(unsafe_from_address=Int(rej.unsafe_ptr()))
    var cim = List[UInt64](length=m + 1 if method == MT_HOMMEL else 1, fill=0)
    if method == MT_HOMMEL:
        var cp = PW(unsafe_from_address=Int(cim.unsafe_ptr()))
        if m > 1:
            var units = max(1, host_predict_task_count_work(m - 1, m * m))
            var chunk = host_predict_chunk(m - 1, units)

            def mins(unit: Int) {imm cp, imm sp, imm m, imm chunk}:
                for u in range(unit * chunk, min((unit + 1) * chunk, m - 1)):  # this task's mm = u + 2
                    mt_hommel_c_unit(u + 2, sp, m, cp)

            host_parallelize(mins, units)
        var p_units = max(1, host_predict_task_count_work(m, m * m))
        var p_chunk = host_predict_chunk(m, p_units)

        def fold(unit: Int) {imm cp, imm sp, imm qp, imm m, imm p_chunk}:
            for l in range(unit * p_chunk, min((unit + 1) * p_chunk, m)):  # this task's positions
                mt_hommel_fold_unit(l, sp, m, cp, qp)

        host_parallelize(fold, p_units)
    status[0] = Int64(mt_sorted_words(sp, m, method, UInt64(p[4]), maxiter, UInt64(p[5]), UInt64(p[6]),
                                      UInt64(p[7]), qp, rp))

    def scatter(c: Int) {imm m, imm in_sorted, imm vp, imm sp, imm qp, imm rp, imm dst, imm mask}:
        for i in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, m)):  # the chunk's hypotheses
            var at = i if in_sorted else pj_last_at(sp, m, vp[i])
            dst[i] = qp[at]
            mask[i] = rp[at]

    host_parallelize(scatter, chunks)
    _ = len(vals)
    _ = len(srt)
    _ = len(ids)
    _ = len(q)
    _ = len(rej)
    _ = len(cim)
