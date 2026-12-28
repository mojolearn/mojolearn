# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The time-varying Cox model's own device steps (lane NEW-BIOMED, 2026-12-06): the start-stop concordance of a
fitted model on the GPU column. The fit itself is the shared Cox fit's device column (survival/survival_device.mojo
through survival/native_entry.mojo, entry = start); only what survival/cox_tv.mojo adds runs here, on the same
bodies:

  k_tv_eta          one row per thread: (x - mean) . params (`tv_eta_body`)
  k_tv_concordance  one row per thread: the row's integer pair counts (`tv_concordance_row_body`)
  k_tv_sum          one chunk of TV_SUM_CHUNK count pairs per thread, level by level until one pair is left: integer
                    sums, exact in any order (the same answer as the host column's sum)

THE HOST, per call: one upload of the table's float64 words (start, stop, event, x, the codes), the fitted mean and
params (p words), the driver loop over the reduction levels (about log_1024 n launches), one download of two words.
No host loop over rows. Module state: none (the core's DeviceContext slot).
"""
from max.gpu import block_dim, block_idx, thread_idx
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.device_lent import device_view, answer_words, device_answer_end
from core.member_dtypes import MEMBER_F64
from survival.w64 import WP64, IP32
from survival.cox_tv import CoxTvTable, tv_eta_body, tv_concordance_row_body
from survival.cox_tv_diag import tv_path_body

comptime TV_TPB = 256
comptime TV_SUM_CHUNK = 1024
comptime I64P = MutPointer[Int64, MutAnyOrigin]

# (lane w911: the runs' context is the core's, core/core_devctx_slot.mojo, which is the session's queue; this file's own
# slot, "MojolearnBiomedCoxTvContext*V1", is deleted)

@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(total: Int) -> Int:
    return (max(total, 1) + TV_TPB - 1) // TV_TPB


def k_tv_eta(x: WP64, mean: WP64, params: WP64, p: Int32, eta: WP64, n: Int32):
    var i = _tid()
    if i >= Int(n):
        return
    tv_eta_body(i, x, mean, params, Int(p), eta)


def k_tv_concordance(start: WP64, stop: WP64, event: WP64, eta: WP64, strata: IP32, has_strata: Int32, n: Int32,
                     counts: I64P):
    var i = _tid()
    if i >= Int(n):
        return
    tv_concordance_row_body(i, start, stop, event, eta, strata, has_strata != 0, Int(n), counts)


def k_tv_sum(src: I64P, count: Int32, dst: I64P):
    """Chunk c of `count` (twice, pairs) word pairs summed into dst pair c (integers: any order is exact)."""
    var c = _tid()
    var total = Int(count)
    var first = c * TV_SUM_CHUNK
    if first >= total:
        return
    var twice = Int64(0)
    var pairs = Int64(0)
    for q in range(first, min(first + TV_SUM_CHUNK, total)):  # this chunk's pairs
        twice += src[unsafe_offset=2 * q]
        pairs += src[unsafe_offset=2 * q + 1]
    dst[unsafe_offset=2 * c] = twice
    dst[unsafe_offset=2 * c + 1] = pairs


def k_tv_path(bounds: IP32, start: WP64, stop: WP64, x: WP64, strata: IP32, has_strata: Int32, mean: WP64,
              params: WP64, p: Int32, base_t: WP64, base_h: WP64, nb: Int32, k: Int32, times: WP64, nt: Int32,
              cum_dst: WP64, surv_dst: WP64, n_subjects: Int32):
    var s = _tid()
    if s >= Int(n_subjects):
        return
    tv_path_body(s, bounds, start, stop, x, strata, has_strata != 0, mean, params, Int(p), base_t, base_h, Int(nb),
                 Int(k), times, Int(nt), cum_dst, surv_dst)


def tv_path_device(bounds: List[Int32], start: Int, stop: Int, x: Int, strata: Int, has_strata: Bool, n: Int,
                   mean: Int, params: Int, p: Int, base_t: Int, base_h: Int, nb: Int, k: Int, times: Int, nt: Int,
                   cum_dst: Int, surv_dst: Int) raises:
    """survival/cox_tv_diag.mojo `tv_path_host` on the device: one subject per thread, the same body; the float64
    inputs at the given host addresses go up once, the two subjects x nt outputs come down once."""
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    var n_subjects = len(bounds) - 1
    var bdev = _up_i32(ctx, Int(bounds.unsafe_ptr()), n_subjects + 1)
    var sdev = _up_u64(ctx, start, n)
    var stdev = _up_i32(ctx, strata, n if has_strata else 1)
    tv_path_on(ctx, bdev, n_subjects, sdev, stop, x, stdev, has_strata, n, mean, params, p, base_t, base_h, nb, k,
               times, nt, cum_dst, surv_dst, 0, False)
    _ = bdev^
    _ = sdev^
    _ = stdev^
    _ = len(bounds)


#: `tv_path_on`'s `there` bits: the request's address slot of an input that lies in device memory
comptime TV_PATH_STOP = 1 << 2
comptime TV_PATH_X = 1 << 3
comptime TV_PATH_MEAN = 1 << 5
comptime TV_PATH_PARAMS = 1 << 6
comptime TV_PATH_BASE_T = 1 << 7
comptime TV_PATH_BASE_H = 1 << 8
comptime TV_PATH_TIMES = 1 << 9


def tv_path_on(ctx: DeviceContext, mut bdev: DeviceBuffer[DType.int32], n_subjects: Int,
               mut sdev: DeviceBuffer[DType.uint64], stop: Int, x: Int, mut stdev: DeviceBuffer[DType.int32],
               has_strata: Bool, n: Int, mean: Int, params: Int, p: Int, base_t: Int, base_h: Int, nb: Int, k: Int,
               times: Int, nt: Int, cum_dst: Int, surv_dst: Int, there: Int, answers_there: Bool) raises:
    """`tv_path_device` on `ctx`'s stream with the subjects' bounds, the starts and the strata codes on the device
    already. An input whose TV_PATH_* bit is in `there` is read where it lies; `answers_there`: the two outputs are
    device memory, written by the launch itself and published (core/device_lent.mojo `device_answer_end`)."""
    var odev = _in_u64(ctx, stop, n, there & TV_PATH_STOP)
    var xdev = _in_u64(ctx, x, n * p, there & TV_PATH_X)
    var mdev = _in_u64(ctx, mean, p, there & TV_PATH_MEAN)
    var pdev = _in_u64(ctx, params, p, there & TV_PATH_PARAMS)
    var btdev = _in_u64(ctx, base_t, nb, there & TV_PATH_BASE_T)
    var bhdev = _in_u64(ctx, base_h, nb * k, there & TV_PATH_BASE_H)
    var tdev = _in_u64(ctx, times, nt, there & TV_PATH_TIMES)
    var cells = nt * n_subjects
    var cdev = answer_words[DType.uint64](ctx, cum_dst, cells, answers_there)
    var vdev = answer_words[DType.uint64](ctx, surv_dst, cells, answers_there)
    ctx.enqueue_function[k_tv_path](
        bdev.unsafe_ptr(), sdev.unsafe_ptr(), odev.unsafe_ptr(), xdev.unsafe_ptr(), stdev.unsafe_ptr(),
        Int32(1) if has_strata else Int32(0), mdev.unsafe_ptr(), pdev.unsafe_ptr(), Int32(p), btdev.unsafe_ptr(),
        bhdev.unsafe_ptr(), Int32(nb), Int32(k), tdev.unsafe_ptr(), Int32(nt), cdev.unsafe_ptr(), vdev.unsafe_ptr(),
        Int32(n_subjects), grid_dim=(_grid(n_subjects), 1, 1), block_dim=(TV_TPB, 1, 1),
    )
    if cells > 0:
        if answers_there:
            device_answer_end(ctx, cum_dst, cells, MEMBER_F64, False)
            device_answer_end(ctx, surv_dst, cells, MEMBER_F64)
        else:
            var cview = cdev.create_sub_buffer[DType.uint64](0, cells)
            var vview = vdev.create_sub_buffer[DType.uint64](0, cells)
            ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=cum_dst),
                             src_buf=cview)
            ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=surv_dst),
                             src_buf=vview)
            ctx.synchronize()
            _ = cview^
            _ = vview^
    _ = odev^
    _ = xdev^
    _ = mdev^
    _ = pdev^
    _ = btdev^
    _ = bhdev^
    _ = tdev^
    _ = cdev^
    _ = vdev^


def _in_u64(ctx: DeviceContext, addr: Int, n: Int, there: Int) raises -> DeviceBuffer[DType.uint64]:
    """An input's words where they lie on the device (`there` nonzero: lane w911), else the one upload."""
    if there != 0 and n > 0:
        return device_view[DType.uint64](ctx, addr, n)
    return _up_u64(ctx, addr, n)


def _up_u64(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


def _up_i32(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


def cox_tv_concordance_device(table: CoxTvTable, mean: List[Float64], params: List[Float64]) raises -> Float64:
    """survival/cox_tv.mojo `cox_tv_concordance_host` on the device: the same bodies, the same integer counts, over a
    host table uploaded here (the function's form of host arrays). A fit computes it on the buffers its device fit already
    holds, the function on arrays lent on the device (`cox_tv_concordance_on`: lane design-choices decision 2; survival/
    cox_tv_request_device.mojo)."""
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    var n = table.n
    var p = table.p
    var x = _up_u64(ctx, Int(table.x.unsafe_ptr()), n * p)
    var start = _up_u64(ctx, Int(table.start.unsafe_ptr()), n)
    var stop = _up_u64(ctx, Int(table.stop.unsafe_ptr()), n)
    var event = _up_u64(ctx, Int(table.event.unsafe_ptr()), n)
    var strata = _up_i32(ctx, Int(table.strata.unsafe_ptr()), n if table.has_strata else 1)
    var c = cox_tv_concordance_on(ctx, x, start, stop, event, strata, table.has_strata, n, p, mean, params)
    _ = x^
    _ = start^
    _ = stop^
    _ = event^
    _ = strata^
    return c


def cox_tv_concordance_on(ctx: DeviceContext, mut x: DeviceBuffer[DType.uint64], mut start: DeviceBuffer[DType.uint64],
                          mut stop: DeviceBuffer[DType.uint64], mut event: DeviceBuffer[DType.uint64],
                          mut strata: DeviceBuffer[DType.int32], has_strata: Bool, n: Int, p: Int,
                          mean: List[Float64], params: List[Float64]) raises -> Float64:
    """The start-stop concordance on a table already on the device (read only), on `ctx`'s stream: only the fitted
    mean and params (p words each) go up, two count words come down."""
    var mdev = _up_u64(ctx, Int(mean.unsafe_ptr()), p)
    var pdev = _up_u64(ctx, Int(params.unsafe_ptr()), p)
    var eta = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    ctx.enqueue_function[k_tv_eta](
        x.unsafe_ptr(), mdev.unsafe_ptr(), pdev.unsafe_ptr(), Int32(p), eta.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(TV_TPB, 1, 1),
    )
    var counts = ctx.enqueue_create_buffer[DType.int64](max(2 * n, 2))
    var has = Int32(1) if has_strata else Int32(0)
    ctx.enqueue_function[k_tv_concordance](
        start.unsafe_ptr(), stop.unsafe_ptr(), event.unsafe_ptr(), eta.unsafe_ptr(), strata.unsafe_ptr(), has,
        Int32(n), counts.unsafe_ptr(), grid_dim=(_grid(n), 1, 1), block_dim=(TV_TPB, 1, 1),
    )
    var level = counts^
    var count = n
    # each level is read by the next one's queued launch: held to the wait below (lane w697c)
    var held = List[DeviceBuffer[DType.int64]]()
    while count > 1:  # driver-loop: over the reduction levels (log_1024 n)
        var next_count = (count + TV_SUM_CHUNK - 1) // TV_SUM_CHUNK
        var nxt = ctx.enqueue_create_buffer[DType.int64](max(2 * next_count, 2))
        ctx.enqueue_function[k_tv_sum](
            level.unsafe_ptr(), Int32(count), nxt.unsafe_ptr(),
            grid_dim=(_grid(next_count), 1, 1), block_dim=(TV_TPB, 1, 1),
        )
        held.append(level^)
        level = nxt^
        count = next_count
    var words = List[Int64](length=2, fill=Int64(0))
    var view = level.create_sub_buffer[DType.int64](0, 2)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())),
                     src_buf=view)
    ctx.synchronize()
    _ = held^
    _ = view^
    _ = len(mean)  # read by the queued uploads, drained by the wait above
    _ = len(params)
    _ = mdev^
    _ = pdev^
    _ = eta^
    _ = level^
    if words[1] == 0:
        return nan_f64()  # the one float64 NaN word, a constant
    return Float64(words[0]) / (2.0 * Float64(words[1]))
