# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the magnitudes a tree fit's fixed-point scale is chosen from (no GPU import, so a CPU-only
image can use it): the blocked sum of |values| and, for a fit with a bootstrap, the largest |value|
(checks/fixed_point.mojo `choose_scale_drawn`, `choose_scale_weight_drawn`). The device's are
xtrees/common/weight_scan_device.mojo `device_label_bounds` and `device_weight_drawn_bounds`: the same words."""
from std.memory import bitcast
from checks.numerics import ftz
from core.abs_sum_blocked_host import host_abs_sum_blocked
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct MagnitudeBounds(Copyable, Movable):
    var total: Float64
    """The blocked sum of |value| (core/abs_sum_blocked.mojo's order)."""
    var largest: Float64
    """The largest |value|; 0 when it was not asked for."""


@always_inline
def weighted_label(w: Float32, y: Float32) -> Float32:
    """`ftz(w * y)`: one IEEE float32 product (no addend, so nothing to contract), flushed. The one body of
    `weighted_labels_kernel` (weight_scan_device.mojo), the multi-output columns kernel and the host column."""
    return ftz(w * y)


def host_max_abs(addr: Int, n: Int) -> Float64:
    """The largest |value| of the `n` Float32 words at `addr`: each task's own maximum over its contiguous rows, then
    the maximum of those (the word does not depend on the split)."""
    if n <= 0:
        return Float64(0)
    var src = _F32P(unsafe_from_address=addr)
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var tops = List[UInt32](length=tasks, fill=UInt32(0))
    var tp = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(tops.unsafe_ptr()))

    def scan_task(unit: Int) {imm src, imm tp, imm chunk, imm n}:
        var mine = UInt32(0)
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            var word = bitcast[DType.uint32](src[unsafe_offset=i]) & UInt32(0x7FFFFFFF)
            if word > mine:
                mine = word
        tp[unsafe_offset=unit] = mine

    host_parallelize(scan_task, tasks)
    var top = UInt32(0)
    for k in range(len(tops)):  # small-loop(the host tasks)
        top = max(top, tops[k])
    return Float64(bitcast[DType.float32](top))


def host_label_bounds(addr: Int, n: Int, want_largest: Bool) -> MagnitudeBounds:
    """`device_label_bounds` on the host, over the `n` Float32 words at `addr`."""
    var largest = host_max_abs(addr, n) if want_largest else Float64(0)
    return MagnitudeBounds(host_abs_sum_blocked(addr, n), largest)


def host_weight_drawn_bounds(addr: Int, weights: Int, n: Int) -> MagnitudeBounds:
    """`device_weight_drawn_bounds` on the host: the blocked sum of |`weighted_label(w, y)`| and the largest |y|, `y`
    the `n` Float32 words at `addr`, `w` those at `weights`."""
    if n <= 0:
        return MagnitudeBounds(Float64(0), Float64(0))
    var z = List[Float32](length=n, fill=Float32(0))
    var zp = _F32P(unsafe_from_address=Int(z.unsafe_ptr()))
    var yp = _F32P(unsafe_from_address=addr)
    var wp = _F32P(unsafe_from_address=weights)
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def product_task(unit: Int) {imm zp, imm yp, imm wp, imm chunk, imm n}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            zp[unsafe_offset=i] = weighted_label(wp[unsafe_offset=i], yp[unsafe_offset=i])

    host_parallelize(product_task, tasks)
    var total = host_abs_sum_blocked(Int(z.unsafe_ptr()), n)
    _ = len(z)  # read through its address above
    return MagnitudeBounds(total, host_max_abs(addr, n))
