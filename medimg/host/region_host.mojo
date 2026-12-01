# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Connected regions and binary morphology on the host column (lane nf-medimg, 2026-12-01). HOST ONLY: no
DeviceContext, no kernel. Every operation is medimg/region_device.mojo's: the same bodies (medimg/region_body.mojo)
per voxel, the same Jacobi steps and stopping word, the same numbering, the same pick order. Every decision is an
integer, so the words are the device's whatever the split.

Independent units split across the host pool (`host_parallelize`): contiguous ranges of voxels for every per-voxel
step; the exclusive scan in two levels (per-task counts, the task totals in task order, per-task ranks); the
largest-region pick per task, the task words folded in task order.
"""
from std.atomic import Atomic
from std.math import ceildiv

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from medimg.body import MiF32Ptr, MiI32Ptr, MiU8Ptr, MiI64Ptr
from medimg.region_body import (
    MI_LAB_NONE, MI_LAB_BORDER, mi_on_border, mi_label_ok, mi_prop_point, mi_erode_point, mi_dilate_point,
    mi_region_key, mi_key_label, mi_key_size,
)
from medimg.plan import (
    RW_RANK, RW_DIMS, RW_NOFF, RW_OFFS, RW_BACKGROUND_SET, LF_BACKGROUND, RW_NUM_COMPONENTS, RW_KIND,
    RW_ITERATIONS, RW_BORDER, BW_N, BW_K, MI_MORPH_ERODE, MI_MORPH_DILATE, MI_MORPH_OPEN, MI_MORPH_CLOSE,
    mi_check_dims,
)

comptime MiU64Ptr = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def _f(addr: Int) -> MiF32Ptr:
    return MiF32Ptr(unsafe_from_address=addr)


@always_inline
def _i(addr: Int) -> MiI32Ptr:
    return MiI32Ptr(unsafe_from_address=addr)


@always_inline
def _b(addr: Int) -> MiU8Ptr:
    return MiU8Ptr(unsafe_from_address=addr)


@always_inline
def _l(addr: Int) -> MiI64Ptr:
    return MiI64Ptr(unsafe_from_address=addr)


def _tasks(n: Int, cost: Int) -> Int:
    return host_predict_task_count_work(n, n * max(cost, 1))


struct _HostRegion(Movable):
    """The region words of one call (medimg/plan.mojo), the offsets as a host list."""
    var rank: Int
    var d0: Int
    var d1: Int
    var d2: Int
    var n: Int
    var n_off: Int
    var offs: List[Int32]

    def __init__(out self, p: List[Int]) raises:
        self.rank = p[RW_RANK]
        self.d0 = p[RW_DIMS]
        self.d1 = p[RW_DIMS + 1]
        self.d2 = p[RW_DIMS + 2]
        mi_check_dims(self.rank, self.d0, self.d1, self.d2)
        self.n = self.d0 * self.d1 * self.d2
        self.n_off = p[RW_NOFF]
        if self.n_off < 0 or self.n_off > 27:
            raise Error("medimg native ABI: invalid neighbourhood size " + String(self.n_off))
        self.offs = List[Int32](length=max(self.n_off, 1), fill=Int32(13))
        for k in range(self.n_off):  # small-loop(at most MI_MAX_OFFSETS codes)
            var code = p[RW_OFFS + k]
            if code < 0 or code > 26:
                raise Error("medimg native ABI: invalid offset code " + String(code))
            self.offs[k] = Int32(code)

    def offs_addr(self) -> Int:
        return Int(self.offs.unsafe_ptr())


def _propagate_host(img: Int, la: Int, lb: Int, r: _HostRegion, same: Bool) -> Bool:
    """medimg/region_device.mojo `_propagate` on the host: Jacobi steps from `la` until one changes no label;
    returns whether the result is in `lb`."""
    var n = r.n
    var tasks = _tasks(n, 4 * max(r.n_off, 1))
    var chunk = ceildiv(max(n, 1), tasks)
    var flags = List[Int32](length=tasks, fill=Int32(0))
    var fp = Int(flags.unsafe_ptr())
    var op = r.offs_addr()
    var n_off = r.n_off
    var d0 = r.d0
    var d1 = r.d1
    var d2 = r.d2
    var in_b = False
    while True:  # driver-loop: over propagation steps, until a step changes no label
        var src = lb if in_b else la
        var dst = la if in_b else lb

        def step(u: Int) {imm img, imm src, imm dst, imm fp, imm op, imm n_off, imm same, imm n, imm chunk,
                          imm d0, imm d1, imm d2}:
            var s = _i(src)
            var d = _i(dst)
            var changed = Int32(0)
            for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
                var m = mi_prop_point(_f(img), s, t, _i(op), n_off, same, d0, d1, d2)
                d[t] = m
                if m != s[t]:
                    changed = Int32(1)
            var fl = _i(fp)
            fl[u] = changed

        host_parallelize(step, tasks)
        in_b = not in_b
        var seen = False
        for u in range(tasks):  # small-loop(one word per task)
            if flags[u] != 0:
                seen = True
        if not seen:
            break
    _ = len(flags)
    _ = len(r.offs)
    return in_b


def medimg_label_host(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation 3 on the host column; returns the region count."""
    var r = _HostRegion(p)
    var n = r.n
    var img = a[0]
    var la_l = List[Int32](length=max(n, 1), fill=Int32(0))
    var lb_l = List[Int32](length=max(n, 1), fill=Int32(0))
    var la = Int(la_l.unsafe_ptr())
    var lb = Int(lb_l.unsafe_ptr())
    var background = Float32(f[LF_BACKGROUND])
    var has_bg = p[RW_BACKGROUND_SET] != 0
    var tasks = _tasks(n, 4)
    var chunk = ceildiv(max(n, 1), tasks)
    var bad = List[Int32](length=tasks, fill=Int32(0))
    var bp = Int(bad.unsafe_ptr())

    def init(u: Int) {imm img, imm la, imm bp, imm background, imm has_bg, imm n, imm chunk}:
        var v = _f(img)
        var lab = _i(la)
        var flag = _i(bp)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            if not mi_label_ok(v[t]):
                flag[u] = Int32(1)
            lab[t] = MI_LAB_NONE if (has_bg and v[t] == background) else Int32(t)

    host_parallelize(init, tasks)
    for u in range(tasks):  # small-loop(one word per task)
        if bad[u] != 0:
            raise Error("ValueError: medimg.label: label_image must hold integers below 2**24 in magnitude")
    var in_b = _propagate_host(img, la, lb, r, True)
    var lab = lb if in_b else la
    # the numbering: per task its roots, the task totals in task order, then per task the ranks
    var counts = List[Int](length=tasks, fill=0)
    var cp = Int(counts.unsafe_ptr())
    var scan = List[Int32](length=max(n, 1), fill=Int32(0))
    var sp = Int(scan.unsafe_ptr())

    def roots(u: Int) {imm lab, imm cp, imm n, imm chunk}:
        var l = _i(lab)
        var c = 0
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            if l[t] == Int32(t):
                c += 1
        var cc = MutPointer[Int, MutAnyOrigin](unsafe_from_address=cp)
        cc[u] = c

    host_parallelize(roots, tasks)
    var offsets = List[Int](length=tasks, fill=0)
    var run = 0
    for u in range(tasks):  # small-loop(one total per task, in task order)
        offsets[u] = run
        run += counts[u]
    var op = Int(offsets.unsafe_ptr())

    def ranks(u: Int) {imm lab, imm sp, imm op, imm n, imm chunk}:
        var l = _i(lab)
        var s = _i(sp)
        var at = MutPointer[Int, MutAnyOrigin](unsafe_from_address=op)[u]
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            s[t] = Int32(at)
            if l[t] == Int32(t):
                at += 1

    host_parallelize(ranks, tasks)
    var dst = a[1]

    def relabel(u: Int) {imm lab, imm sp, imm dst, imm n, imm chunk}:
        var l = _i(lab)
        var s = _i(sp)
        var o = _l(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            var m = l[t]
            o[t] = Int64(0) if m == MI_LAB_NONE else Int64(Int(s[Int(m)]) + 1)

    host_parallelize(relabel, tasks)
    _ = len(la_l)
    _ = len(lb_l)
    _ = len(scan)
    _ = len(counts)
    _ = len(offsets)
    _ = len(bad)
    return run


def medimg_label_max_host(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation 4 on the host column."""
    var n = p[BW_N]
    var src = a[0]
    var tasks = _tasks(n, 2)
    var chunk = ceildiv(max(n, 1), tasks)
    var words = List[Int](length=2 * tasks, fill=0)
    var wp = Int(words.unsafe_ptr())

    def task(u: Int) {imm src, imm wp, imm n, imm chunk}:
        var v = _f(src)
        var mx = 0
        var bad = 0
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            var x = v[t]
            if not mi_label_ok(x) or x < Float32(0):
                bad = 1
            elif Int(x) > mx:
                mx = Int(x)
        var w = MutPointer[Int, MutAnyOrigin](unsafe_from_address=wp)
        w[2 * u] = mx
        w[2 * u + 1] = bad

    host_parallelize(task, tasks)
    var mx = 0
    for u in range(tasks):  # small-loop(one word pair per task)
        if words[2 * u + 1] != 0:
            raise Error("ValueError: medimg.region_sizes: labels must be non-negative integers below 2**24")
        if words[2 * u] > mx:
            mx = words[2 * u]
    return mx


def medimg_bincount_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 5 on the host column: integer atomics into the caller's Int64 counts (exact in any order)."""
    var n = p[BW_N]
    var k = p[BW_K]
    var src = a[0]
    var dst = a[1]
    var ztasks = _tasks(k, 1)
    var zchunk = ceildiv(max(k, 1), ztasks)

    def clear(u: Int) {imm dst, imm k, imm zchunk}:
        var o = _l(dst)
        for j in range(u * zchunk, min(k, (u + 1) * zchunk)):  # native data loop (one task's count words)
            o[j] = Int64(0)

    host_parallelize(clear, ztasks)
    var tasks = _tasks(n, 2)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm dst, imm n, imm chunk}:
        var v = _f(src)
        var o = _l(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            _ = Atomic.fetch_add(o + Int(v[t]), Int64(1))

    host_parallelize(task, tasks)


def medimg_largest_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 6 on the host column."""
    var r = _HostRegion(p)
    var n = r.n
    var picks = p[RW_NUM_COMPONENTS]
    var img = a[0]
    var la_l = List[Int32](length=max(n, 1), fill=Int32(0))
    var lb_l = List[Int32](length=max(n, 1), fill=Int32(0))
    var la = Int(la_l.unsafe_ptr())
    var lb = Int(lb_l.unsafe_ptr())
    var tasks = _tasks(n, 4)
    var chunk = ceildiv(max(n, 1), tasks)

    def init(u: Int) {imm img, imm la, imm n, imm chunk}:
        var v = _f(img)
        var lab = _i(la)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            lab[t] = Int32(t) if v[t] != Float32(0) else MI_LAB_NONE

    host_parallelize(init, tasks)
    var in_b = _propagate_host(img, la, lb, r, False)
    var lab = lb if in_b else la
    var sizes_l = List[Int32](length=max(n, 1), fill=Int32(0))
    var sp = Int(sizes_l.unsafe_ptr())

    def count(u: Int) {imm lab, imm sp, imm n, imm chunk}:
        var l = _i(lab)
        var s = _i(sp)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            var m = l[t]
            if m != MI_LAB_NONE:
                _ = Atomic.fetch_add(s + Int(m), Int32(1))

    host_parallelize(count, tasks)
    var keep_l = List[UInt8](length=max(n, 1), fill=UInt8(0))
    var kp = Int(keep_l.unsafe_ptr())
    var best_l = List[UInt64](length=tasks, fill=UInt64(0))
    var bp = Int(best_l.unsafe_ptr())
    for _ in range(picks):  # driver-loop: over the regions asked for (num_components)

        def pick(u: Int) {imm lab, imm sp, imm kp, imm bp, imm n, imm chunk}:
            var l = _i(lab)
            var s = _i(sp)
            var keep = _b(kp)
            var best = UInt64(0)
            for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
                if l[t] == Int32(t) and keep[t] == UInt8(0):
                    var key = mi_region_key(s[t], t)
                    if key > best:
                        best = key
            var bb = MiU64Ptr(unsafe_from_address=bp)
            bb[u] = best

        host_parallelize(pick, tasks)
        var best = UInt64(0)
        for u in range(tasks):  # small-loop(one word per task)
            if best_l[u] > best:
                best = best_l[u]
        if mi_key_size(best) > 0:
            keep_l[mi_key_label(best)] = UInt8(1)
    var dst = a[1]

    def mask(u: Int) {imm lab, imm kp, imm dst, imm n, imm chunk}:
        var l = _i(lab)
        var keep = _b(kp)
        var o = _b(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            var m = l[t]
            o[t] = UInt8(0) if m == MI_LAB_NONE else keep[Int(m)]

    host_parallelize(mask, tasks)
    _ = len(la_l)
    _ = len(lb_l)
    _ = len(sizes_l)
    _ = len(keep_l)
    _ = len(best_l)


def medimg_fill_holes_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 7 on the host column."""
    var r = _HostRegion(p)
    var n = r.n
    var img = a[0]
    var la_l = List[Int32](length=max(n, 1), fill=Int32(0))
    var lb_l = List[Int32](length=max(n, 1), fill=Int32(0))
    var la = Int(la_l.unsafe_ptr())
    var lb = Int(lb_l.unsafe_ptr())
    var tasks = _tasks(n, 4)
    var chunk = ceildiv(max(n, 1), tasks)
    var rank = r.rank
    var d0 = r.d0
    var d1 = r.d1
    var d2 = r.d2

    def init(u: Int) {imm img, imm la, imm n, imm chunk, imm rank, imm d0, imm d1, imm d2}:
        var v = _f(img)
        var lab = _i(la)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            if v[t] != Float32(0):
                lab[t] = MI_LAB_NONE
            elif mi_on_border(t, rank, d0, d1, d2):
                lab[t] = MI_LAB_BORDER
            else:
                lab[t] = Int32(t)

    host_parallelize(init, tasks)
    var in_b = _propagate_host(img, la, lb, r, False)
    var lab = lb if in_b else la
    var dst = a[1]

    def mask(u: Int) {imm img, imm lab, imm dst, imm n, imm chunk}:
        var v = _f(img)
        var l = _i(lab)
        var o = _b(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            o[t] = UInt8(1) if (v[t] != Float32(0) or l[t] != MI_LAB_BORDER) else UInt8(0)

    host_parallelize(mask, tasks)
    _ = len(la_l)
    _ = len(lb_l)


def _morph_pass_host(ua: Int, ub: Int, in_b: Bool, r: _HostRegion, border: Int, dilate: Bool,
                     iterations: Int) -> Bool:
    """medimg/region_device.mojo `_morph_pass` on the host."""
    var n = r.n
    var tasks = _tasks(n, 2 * max(r.n_off, 1))
    var chunk = ceildiv(max(n, 1), tasks)
    var flags = List[Int32](length=tasks, fill=Int32(0))
    var fp = Int(flags.unsafe_ptr())
    var op = r.offs_addr()
    var n_off = r.n_off
    var d0 = r.d0
    var d1 = r.d1
    var d2 = r.d2
    var bword = UInt8(1) if border != 0 else UInt8(0)
    var cur = in_b
    var done = 0
    while True:  # driver-loop: over the iterations (a parameter), or over steps until one changes no word
        var src = ub if cur else ua
        var dst = ua if cur else ub

        def step(u: Int) {imm src, imm dst, imm fp, imm op, imm n_off, imm bword, imm dilate, imm n, imm chunk,
                          imm d0, imm d1, imm d2}:
            var s = _b(src)
            var d = _b(dst)
            var changed = Int32(0)
            for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
                var v: UInt8
                if dilate:
                    v = mi_dilate_point(s, t, _i(op), n_off, bword, d0, d1, d2)
                else:
                    v = mi_erode_point(s, t, _i(op), n_off, bword, d0, d1, d2)
                d[t] = v
                if v != s[t]:
                    changed = Int32(1)
            var fl = _i(fp)
            fl[u] = changed

        host_parallelize(step, tasks)
        cur = not cur
        done += 1
        if iterations >= 1:
            if done >= iterations:
                break
        else:
            var seen = False
            for u in range(tasks):  # small-loop(one word per task)
                if flags[u] != 0:
                    seen = True
            if not seen:
                break
    _ = len(flags)
    _ = len(r.offs)
    return cur


def medimg_morph_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 8 on the host column."""
    var r = _HostRegion(p)
    var n = r.n
    var kind = p[RW_KIND]
    var iterations = p[RW_ITERATIONS]
    var border = p[RW_BORDER]
    var img = a[0]
    var ua_l = List[UInt8](length=max(n, 1), fill=UInt8(0))
    var ub_l = List[UInt8](length=max(n, 1), fill=UInt8(0))
    var ua = Int(ua_l.unsafe_ptr())
    var ub = Int(ub_l.unsafe_ptr())
    var tasks = _tasks(n, 1)
    var chunk = ceildiv(max(n, 1), tasks)

    def binarize(u: Int) {imm img, imm ua, imm n, imm chunk}:
        var v = _f(img)
        var o = _b(ua)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            o[t] = UInt8(1) if v[t] != Float32(0) else UInt8(0)

    host_parallelize(binarize, tasks)
    var in_b = False
    if kind == MI_MORPH_ERODE or kind == MI_MORPH_OPEN:
        in_b = _morph_pass_host(ua, ub, in_b, r, border, False, iterations)
    if kind == MI_MORPH_DILATE or kind == MI_MORPH_OPEN or kind == MI_MORPH_CLOSE:
        in_b = _morph_pass_host(ua, ub, in_b, r, border, True, iterations)
    if kind == MI_MORPH_CLOSE:
        in_b = _morph_pass_host(ua, ub, in_b, r, border, False, iterations)
    var src = ub if in_b else ua
    var dst = a[1]

    def copy(u: Int) {imm src, imm dst, imm n, imm chunk}:
        var s = _b(src)
        var o = _b(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            o[t] = s[t]

    host_parallelize(copy, tasks)
    _ = len(ua_l)
    _ = len(ub_l)
