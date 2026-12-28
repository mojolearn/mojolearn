# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IsotonicRegression's fit on the host column (the CPU-only install and the
host binding, bindings/_mojolearn_x_linear_host.mojo).

cpu-gpu-cleanup c-linear (2026-10-02): this entry and its sort on host
threads moved here out of x_linear/isotonic.mojo, which the device binding
imports, so no GPU-reachable module runs host threads. The device fit is
x_linear/device.mojo `_iso_fit_grid`; both produce the same permutation (the
order (x, y, row) is total) and then run the same statements
(`iso_fit_sorted` here, its grid kernels there).
"""
from x_decomp.ops import FP, IP, ld, st, ldi, sti
from x_linear.isotonic import iso_merge_passes, iso_fit_sorted
from x_linear.isotonic import ISO_IP_ORDERED, iso_ordered_one, iso_pava_fill  # lane w550-a3a: isotonic_regression
from x_linear.isotonic import ISO_ORDERED_POOLS, iso_pool_store, iso_pool_weight  # lane w830: SciPy's pools
from core.host_lanes import host_row_tasks
from core.host_parallel import host_parallelize


def _iso_sort_host(x: FP, y: FP, perm: IP, tmp: IP, nk: Int):
    """perm[0, nk) sorted by (x, y, index): chunks over host tasks, then the
    merge passes over the sorted chunks."""
    var tasks = host_row_tasks(nk, 64)
    if tasks > 64:
        tasks = 64
    if tasks <= 1 or nk < 4096:
        iso_merge_passes(x, y, perm, tmp, 0, nk, 1)
        return
    var chunk = (nk + tasks - 1) // tasks
    def _sort_chunk(task: Int) {imm x, imm y, imm perm, imm tmp, imm nk, imm chunk}:
        var lo = task * chunk
        var hi = lo + chunk
        if hi > nk:
            hi = nk
        if lo < hi:
            iso_merge_passes(x, y, perm, tmp, lo, hi, 1)
    host_parallelize(_sort_chunk, tasks, 64 * nk)
    iso_merge_passes(x, y, perm, tmp, 0, nk, chunk)


def _iso_pools_host(n: Int, inc: Bool, fw: FP, iw: IP, res: FP):
    """The pools of the ordered fit (x_linear/isotonic.mojo ISO_ORDERED_POOLS): counted per chunk of rows, then written
    from each chunk's place, over the host's cores."""
    var tasks = host_row_tasks(n, 4)
    var chunk = (n + tasks - 1) // tasks
    var places = List[Int32](length=tasks + 1, fill=Int32(0))
    var at = IP(unsafe_from_address=Int(places.unsafe_ptr()))

    def _count(task: Int) {imm n, imm inc, imm fw, imm iw, imm at, imm chunk}:
        var c = 0
        for j in range(task * chunk, min(task * chunk + chunk, n)):  # native data loop (one task's rows)
            if iso_pool_weight(j, n, inc, fw, iw) > Float32(0):
                c += 1
        sti(at, task + 1, c)

    host_parallelize(_count, tasks)
    for t in range(tasks):  # small-loop(the tasks' counts)
        places[t + 1] += places[t]

    def _write(task: Int) {imm n, imm inc, imm fw, imm iw, imm at, imm res, imm chunk}:
        var to = ldi(at, task)
        for j in range(task * chunk, min(task * chunk + chunk, n)):  # native data loop (one task's rows)
            var weight = iso_pool_weight(j, n, inc, fw, iw)
            if weight > Float32(0):
                iso_pool_store(to, j, n, weight, res)
                to += 1

    host_parallelize(_write, tasks)
    res.unsafe_bitcast[Int32]().unsafe_store(3 * n, places[tasks])
    _ = len(places)  # the tasks read it through its address


def isotonic_fit_host(x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP, iw: IP):
    """x: n values (d == 1), ANY order; y: targets n | weights n (when
    ip[3] is set; otherwise weights 1).
    ip: [increasing, has_y_min, has_y_max, has_weights]; fp: [y_min, y_max].
    res: m | X_min | X_max | xs n | ys n.
    fw: ux n | uy n | uw n | sx n | sy n | sw n.  iw: target n | perm n | tmp n.
    lane/neural-pass70 (2026-10-01): the rows with a positive weight are
    sorted here by (x, y, row), the stable sort by (x, y) the Python layer
    did over a list of a million pairs, then pool-adjacent-violators over
    the sorted copies: the same order, the same chains, the same bits."""
    var has_w = ldi(ip, 3) != 0
    if ldi(ip, ISO_IP_ORDERED) != 0:
        # lane w550-a3a (scikit-learn's isotonic_regression): the rows are the order; each row its own group
        # (`iso_ordered_one`), the PAVA, fill and clip of the class (`iso_pava_fill`), each row's value into res[0, n)
        # (audit w550-a3a) the two row loops are independent per row: row chunks across the host cores
        # (host_row_tasks, the policy of _iso_sort_host); the PAVA between them is serial by nature (each block
        # merge reads the one before it)
        var otasks = host_row_tasks(n, 4)
        var ochunk = (n + otasks - 1) // otasks
        def _ordered_in(task: Int) {imm y, imm n, imm has_w, imm fw, imm ochunk}:
            for j in range(task * ochunk, min(task * ochunk + ochunk, n)):
                iso_ordered_one(j, y, n, has_w, fw)
        host_parallelize(_ordered_in, otasks)
        iso_pava_fill(n, n, ip, fp, fw, iw)
        def _ordered_out(task: Int) {imm res, imm n, imm fw, imm ochunk}:
            for j in range(task * ochunk, min(task * ochunk + ochunk, n)):
                st(res, j, ld(fw, n + j))
        host_parallelize(_ordered_out, otasks)
        if ldi(ip, ISO_IP_ORDERED) == ISO_ORDERED_POOLS:
            _iso_pools_host(n, ldi(ip, 0) != 0, fw, iw, res)
        return
    var perm = iw.unsafe_offset(n)
    var tmp = iw.unsafe_offset(2 * n)
    var nk = 0
    for i in range(n):
        if not has_w or ld(y, n + i) > Float32(0):
            sti(perm, nk, i)
            nk += 1
    if nk < 1:
        st(res, 0, Float32(0))
        st(res, 1, Float32(0))
        st(res, 2, Float32(0))
        return
    _iso_sort_host(x, y, perm, tmp, nk)
    iso_fit_sorted(x, y, n, ip, fp, res, fw, iw, perm, nk)
