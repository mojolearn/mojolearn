# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal family on the device (lane nf-signal, 2026-12-01); the arithmetic is signal/sig_body.mojo's, the host
column is signal/host/sig_host.mojo (the same bodies, the same words).

ONE UPLOAD OF EACH OPERAND, ONE LAUNCH, ONE DOWNLOAD OF EACH RESULT. Every launch covers every line of the call:
  sig_fir_kernel / sig_fir_zf_kernel   one thread per output word / final-state word (lfilter with a = [1])
  sig_upfirdn_kernel                   one thread per output word (upfirdn, resample_poly)
  sig_iir_kernel, sig_sos_kernel,
  sig_filtfilt_kernel,
  sig_sosfiltfilt_kernel               one thread per line: the DF2T recurrence over the line's samples is sequential
                                       by nature; the states (and filtfilt's forward pass) live in a device
                                       workspace the launch sizes, never in the thread's frame (AGENTS.md part 6:
                                       a per-thread frame is reserved for every device thread)
The host does no arithmetic on values between the upload and the download: the coefficient and initial-state
tables are made on the host by the door (float64 designs rounded once) and uploaded with the input.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr, transfer_download_f32_into
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from signal.sig_body import (
    fir_point, fir_zf_point, iir_line, sos_line, filtfilt_line, sosfiltfilt_line, upfirdn_point,
)
from signal.sig_plan import (
    SigProgram, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT, SIG_OP_UPFIRDN,
)

#: Threads per block of every launch.
comptime SIG_TPB = 256

#: This binding's process DeviceContext slot (one per tier, as every binding names its own).
comptime _SIG_DEVCTX_SLOT = (
    "MojolearnXSignalContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSignalContextFastV1"
)

#: The staging pool of the downloads.
comptime _SIG_POOL = "MojolearnXSignalDownloadV1"


def sig_fir_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    zi: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nc: Int32,
    has_zi: Int32,
    n: Int32,
    inner: Int32,
):
    """Output word e = line x n + t of every line (`fir_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var nn = Int(n)
    var line = e // nn
    fir_point(x, y, b, Int(nc), zi, has_zi != 0, line, e - line * nn, nn, Int(inner))


def sig_fir_zf_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    zf: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    zi: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nc: Int32,
    has_zi: Int32,
    n: Int32,
    inner: Int32,
):
    """Final-state word e = line x (nc - 1) + i of every line (`fir_zf_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var per = Int(nc) - 1
    var line = e // per
    fir_zf_point(x, zf, b, Int(nc), zi, has_zi != 0, line, e - line * per, Int(n), Int(inner))


def sig_upfirdn_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    h: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nh: Int32,
    up: Int32,
    down: Int32,
    r: Int32,
    pre: Int32,
    n_in: Int32,
    n_out: Int32,
    inner: Int32,
):
    """Output word e = line x n_out + m of every line (`upfirdn_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var no = Int(n_out)
    var line = e // no
    upfirdn_point(x, y, h, Int(nh), Int(up), Int(down), Int(r), Int(pre), line, e - line * no, Int(n_in), no,
                  Int(inner))


def sig_iir_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    st: MutPointer[Float32, MutAnyOrigin],
    zi: MutPointer[Float32, MutAnyOrigin],
    zf: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    nc: Int32,
    has_zi: Int32,
    has_zf: Int32,
    n: Int32,
    inner: Int32,
):
    """Line `line` of lfilter(b, a, x) (`iir_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    iir_line(x, y, b, a, Int(nc), st, zi, has_zi != 0, zf, has_zf != 0, line, Int(n), Int(inner))


def sig_sos_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    sos: MutPointer[Float32, MutAnyOrigin],
    st: MutPointer[Float32, MutAnyOrigin],
    zi: MutPointer[Float32, MutAnyOrigin],
    zf: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    nsec: Int32,
    has_zi: Int32,
    has_zf: Int32,
    n: Int32,
    inner: Int32,
):
    """Line `line` of sosfilt(sos, x) (`sos_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    sos_line(x, y, sos, Int(nsec), st, zi, has_zi != 0, zf, has_zf != 0, line, Int(lines), Int(n), Int(inner))


def sig_filtfilt_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    zic: MutPointer[Float32, MutAnyOrigin],
    work: MutPointer[Float32, MutAnyOrigin],
    st: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    nc: Int32,
    n: Int32,
    inner: Int32,
    edge: Int32,
    padtype: Int32,
):
    """Line `line` of filtfilt(b, a, x) (`filtfilt_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    filtfilt_line(x, y, b, a, Int(nc), zic, work, st, line, Int(n), Int(inner), Int(edge), Int(padtype))


def sig_sosfiltfilt_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    sos: MutPointer[Float32, MutAnyOrigin],
    zic: MutPointer[Float32, MutAnyOrigin],
    work: MutPointer[Float32, MutAnyOrigin],
    st: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    nsec: Int32,
    n: Int32,
    inner: Int32,
    edge: Int32,
    padtype: Int32,
):
    """Line `line` of sosfiltfilt(sos, x) (`sosfiltfilt_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    sosfiltfilt_line(x, y, sos, Int(nsec), zic, work, st, line, Int(n), Int(inner), Int(edge), Int(padtype))


@always_inline
def _grid(total: Int) -> Int:
    return max((total + SIG_TPB - 1) // SIG_TPB, 1)


def _up(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """`count` words at `addr` on the device; an absent operand (addr 0 or no words) is a one-word buffer the
    kernels never index."""
    if addr == 0 or count < 1:
        return ctx.enqueue_create_buffer[DType.float32](1)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(addr), count, count)


def sig_run_device(p: SigProgram) raises:
    """RUN on the device: the operands up once, one launch (two for lfilter's FIR form with final states), the
    results down once."""
    var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
    var lines = p.lines()
    var per_line = p.states()
    var x = _up(ctx, p.x, lines * p.n)
    var b = _up(ctx, p.b, p.coef_words())
    var a = _up(ctx, p.a, p.nc if p.a != 0 else 0)
    var zic = _up(ctx, p.c, per_line if p.c != 0 else 0)
    var zi = _up(ctx, p.zi, lines * per_line if p.zi != 0 else 0)
    var out_words = lines * p.n_out
    var y = ctx.enqueue_create_buffer[DType.float32](out_words)
    var zf_words = lines * per_line if p.zf != 0 else 0
    var zf = ctx.enqueue_create_buffer[DType.float32](max(zf_words, 1))
    var has_zi = Int32(1 if p.zi != 0 else 0)
    var has_zf = Int32(1 if p.zf != 0 else 0)
    var st = ctx.enqueue_create_buffer[DType.float32](max(lines * per_line, 1))
    var work_words = 1
    if p.op == SIG_OP_FILTFILT or p.op == SIG_OP_SOSFILTFILT:
        work_words = max(lines * p.ext_len(), 1)
    var work = ctx.enqueue_create_buffer[DType.float32](work_words)
    if p.op == SIG_OP_FIR:
        var total = lines * p.n
        ctx.enqueue_function[sig_fir_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), zi.unsafe_ptr(), Int32(total), Int32(p.nc), has_zi,
            Int32(p.n), Int32(p.inner),
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
        if zf_words > 0:
            ctx.enqueue_function[sig_fir_zf_kernel](
                x.unsafe_ptr(), zf.unsafe_ptr(), b.unsafe_ptr(), zi.unsafe_ptr(), Int32(zf_words), Int32(p.nc),
                has_zi, Int32(p.n), Int32(p.inner),
                grid_dim=(_grid(zf_words), 1, 1), block_dim=(SIG_TPB, 1, 1),
            )
    elif p.op == SIG_OP_UPFIRDN:
        ctx.enqueue_function[sig_upfirdn_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), Int32(out_words), Int32(p.nc), Int32(p.p0), Int32(p.p1),
            Int32(p.p2), Int32(p.p3), Int32(p.n), Int32(p.n_out), Int32(p.inner),
            grid_dim=(_grid(out_words), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif p.op == SIG_OP_IIR:
        ctx.enqueue_function[sig_iir_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), a.unsafe_ptr(), st.unsafe_ptr(), zi.unsafe_ptr(),
            zf.unsafe_ptr(), Int32(lines), Int32(p.nc), has_zi, has_zf, Int32(p.n), Int32(p.inner),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif p.op == SIG_OP_SOS:
        ctx.enqueue_function[sig_sos_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), st.unsafe_ptr(), zi.unsafe_ptr(), zf.unsafe_ptr(),
            Int32(lines), Int32(p.nc), has_zi, has_zf, Int32(p.n), Int32(p.inner),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif p.op == SIG_OP_FILTFILT:
        ctx.enqueue_function[sig_filtfilt_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), a.unsafe_ptr(), zic.unsafe_ptr(), work.unsafe_ptr(),
            st.unsafe_ptr(), Int32(lines), Int32(p.nc), Int32(p.n), Int32(p.inner), Int32(p.p0), Int32(p.p1),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[sig_sosfiltfilt_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), zic.unsafe_ptr(), work.unsafe_ptr(), st.unsafe_ptr(),
            Int32(lines), Int32(p.nc), Int32(p.n), Int32(p.inner), Int32(p.p0), Int32(p.p1),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    transfer_download_f32_into[_SIG_POOL](ctx, y, out_words, f32_ptr(p.y))  # waits inside
    if zf_words > 0:
        transfer_download_f32_into[_SIG_POOL](ctx, zf, zf_words, f32_ptr(p.zf))
    # every operand and workspace was read by the launches above, drained by the downloads' waits
    _ = x^
    _ = b^
    _ = a^
    _ = zic^
    _ = zi^
    _ = st^
    _ = work^
    _ = y^
    _ = zf^
