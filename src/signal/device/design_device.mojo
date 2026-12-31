# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal designs on the device (lane gpu-owed-2, 2026-12-02): signal/design_words.mojo's units, one per
thread; the host column is signal/host/design_host.mojo (the same units, the same words).

ONE UPLOAD, ONE DOWNLOAD: the input words (firwin's band edges, the critical frequencies, b and a, the sos table) go
up once, every stage runs in stream order, the output words and the status word come down once.
  design_window_kernel        one thread per window point (get_window)
  design_fir_tap_kernel       one thread per firwin tap; with scale=True then design_fir_gain_kernel (one per tap),
                              design_fir_sum_kernel (one thread: the ascending sum of the gain terms) and
                              design_fir_divide_kernel (one per tap)
  design_iir_kernel           one thread per design (butter / cheby1 / cheby2: serial by nature, zpk2sos pairs one
                              section at a time), its workspace a device buffer, never the thread's frame
  design_lzi_kernel           one thread (lfilter_zi's recurrence, serial by nature)
  design_szi_section_kernel,
  design_szi_scale_kernel     one thread per section; design_szi_scales_kernel one thread (the running gain product)
No module state beyond the signal binding's context."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import ddiv, dmul
from core.device_lent import answer_land, answer_words
from core.fn_entry_kit import FN_F64
from signal.windows import WIN_DPSS, WIN_BOXCAR, WIN_GIVEN
from signal.dpss import DPSS_NORM_APPROXIMATE
from signal.device.dpss_device import dpss_device_into
from signal.design_words import (
    DW, DS_OK, win_value_unit, fir_tap_unit, fir_scale_frequency, fir_gain_unit, fir_gain_sum, iir_unit,
    iir_ws_words, iir_out_words, lzi_unit, szi_section_unit, szi_scales, szi_scale_unit, zpk2tf_unit,
    zpk2tf_ws_words, zpk2sos_unit, zpk2sos_ws_words, sos2tf_unit,
)
from signal.sig_plan import (
    SigProgram, DS_WINDOW, DS_FIRWIN, DS_IIR, DS_LFILTER_ZI, DS_SOSFILT_ZI, DS_ZPK2TF, DS_ZPK2SOS, DS_SOS2TF,
    SIG_ON_ANSWER,
)

comptime _TPB = 256
comptime _SP = MutPointer[Int64, MutAnyOrigin]


from core.launch_words import launch_tid as _tid


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


def design_window_kernel(code: Int32, p0: UInt64, p1: UInt64, count: Int32, center_none: Int32, length: Int32,
                         sym: Int32, dst: DW):
    var i = _tid()
    if i < Int(length):
        dst[unsafe_offset=i] = win_value_unit(i, Int(code), p0, p1, Int(count), center_none != 0, Int(length), sym != 0)


def design_fir_tap_kernel(numtaps: Int32, edges: DW, ne: Int32, code: Int32, p0: UInt64, p1: UInt64, count: Int32,
                          center_none: Int32, dst: DW, sym: Int32):
    var i = _tid()
    if i < Int(numtaps):
        dst[unsafe_offset=i] = fir_tap_unit(i, Int(numtaps), edges, Int(ne), Int(code), p0, p1, Int(count), center_none != 0,
                              sym != 0)


def design_win_mul_kernel(numtaps: Int32, win: DW, dst: DW):
    """firwin with a 'dpss' window (lane new-signal): tap i times the taper's word i."""
    var i = _tid()
    if i < Int(numtaps):
        dst[unsafe_offset=i] = dmul(dst[unsafe_offset=i], win[unsafe_offset=i])


def design_fir_gain_kernel(numtaps: Int32, edges: DW, dst: DW, g: DW):
    var i = _tid()
    if i < Int(numtaps):
        g[unsafe_offset=i] = fir_gain_unit(i, Int(numtaps), dst, fir_scale_frequency(edges))


def design_fir_sum_kernel(numtaps: Int32, g: DW, s: DW):
    """One thread: the ascending sum of the gain terms."""
    if _tid() == 0:
        s[unsafe_offset=0] = fir_gain_sum(g, Int(numtaps))


def design_fir_divide_kernel(numtaps: Int32, s: DW, dst: DW):
    var i = _tid()
    if i < Int(numtaps):
        dst[unsafe_offset=i] = ddiv(dst[unsafe_offset=i], s[unsafe_offset=0])


def design_iir_kernel(order: Int32, wn: DW, nwn: Int32, rp: UInt64, rs: UInt64, btype: Int32, analog: Int32,
                      ftype: Int32, form: Int32, dst: DW, ws: DW, status: _SP):
    """One thread per design (one design per call)."""
    if _tid() == 0:
        var n = Int(nwn)
        iir_unit(Int(order), wn[unsafe_offset=0], wn[unsafe_offset=1] if n > 1 else wn[unsafe_offset=0], n, rp, rs, Int(btype), analog != 0, Int(ftype),
                 Int(form), dst, ws)
        status[unsafe_offset=0] = Int64(dst[unsafe_offset=0])


def design_lzi_kernel(x: DW, lb: Int32, la: Int32, dst: DW, status: _SP):
    """One thread: lfilter_zi (b then a in x)."""
    if _tid() == 0:
        status[unsafe_offset=0] = Int64(lzi_unit(x, Int(lb), x.unsafe_offset(Int(lb)), Int(la), dst))


def design_szi_section_kernel(nsec: Int32, sos: DW, dst: DW, ratio: DW, sstat: DW):
    var s = _tid()
    if s < Int(nsec):
        szi_section_unit(s, sos, dst, ratio, sstat)


def design_szi_scales_kernel(nsec: Int32, ratio: DW, sstat: DW, scale: DW, status: _SP):
    """One thread: the running gain product (a pass over the sections)."""
    if _tid() == 0:
        status[unsafe_offset=0] = Int64(szi_scales(Int(nsec), ratio, sstat, scale))


def design_szi_scale_kernel(nsec: Int32, scale: DW, dst: DW, status: _SP):
    var s = _tid()
    if s < Int(nsec) and status[unsafe_offset=0] == Int64(DS_OK):
        szi_scale_unit(s, scale, dst)


def design_zpk2tf_kernel(x: DW, rows: Int32, nz: Int32, np: Int32, nk: Int32, dst: DW, ws: DW):
    """lane w530-t15: one thread per numerator row and one for the denominator (`zpk2tf_unit`)."""
    var u = _tid()
    if u <= Int(rows):
        zpk2tf_unit(u, x, Int(rows), Int(nz), Int(np), Int(nk), dst, ws)


def design_zpk2sos_kernel(x: DW, nz: Int32, np: Int32, pairing: Int32, analog: Int32, dst: DW, ws: DW,
                          status: _SP):
    """lane w530-t15: one thread (zpk2sos is serial by nature: `zpk2sos_unit`)."""
    if _tid() == 0:
        status[unsafe_offset=0] = Int64(zpk2sos_unit(x, Int(nz), Int(np), Int(pairing), analog != 0, dst, ws))


def design_sos2tf_kernel(x: DW, nsec: Int32, dst: DW):
    """lane w530-t15: thread 0 b, thread 1 a (`sos2tf_unit`)."""
    var u = _tid()
    if u < 2:
        sos2tf_unit(u, x, Int(nsec), dst)


def design_window_into(ctx: DeviceContext, code: Int, p0: UInt64, p1: UInt64, count: Int, center_none: Int,
                       length: Int, sym: Bool, mut dst: DeviceBuffer[DType.uint64],
                       mut spare: DeviceBuffer[DType.uint64], mut hold: List[DeviceBuffer[DType.uint64]]) raises:
    """The window's points into `dst` in stream order (get_window, and a spectral call's window: lane w778); 'dpss' is
    the whole taper, its workspaces kept in `hold` until the caller's wait."""
    if code == WIN_DPSS:
        dpss_device_into(ctx, length, p0, 1, DPSS_NORM_APPROXIMATE, sym, False, dst, spare, hold)
        return
    ctx.enqueue_function[design_window_kernel](
        Int32(code), p0, p1, Int32(count), Int32(center_none), Int32(length), Int32(1 if sym else 0),
        dst.unsafe_ptr(), grid_dim=_grid(length), block_dim=_TPB,
    )


def design_run_device(ctx: DeviceContext, p: SigProgram) raises:
    """RUN of a SIG_OP_DESIGN program on the device (signal/sig_plan.mojo DESIGN): the input up once, the stages in
    stream order, the output and the status down once; an output marked SIG_ON_ANSWER is written where it stays, and the
    status alone comes down."""
    # iir_unit defines every one of its `iir_out_words` (lane w70-signal), so the output buffer must hold them all:
    # refused before any upload, the host driver's same rule (lane w70a-signal). Once per program.
    if p.nc == DS_IIR and p.n_out < iir_out_words(p.p0, p.w21):
        raise Error("RuntimeError: x_signal: design program outside its shapes")
    var n_out = p.n_out
    # lane w783: firwin with a window given by its points, which follow the edges
    var given_win = p.nc == DS_FIRWIN and p.p0 == WIN_GIVEN
    var n_in = max(p.n + (n_out if given_win else 0), 1)
    var x = ctx.enqueue_create_buffer[DType.uint64](n_in)
    if p.n > 0:
        ctx.enqueue_copy(dst_buf=x, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=p.x))
    var stays = p.there(SIG_ON_ANSWER)
    var y = answer_words[DType.uint64](ctx, p.y, n_out, stays)
    var status = ctx.enqueue_create_buffer[DType.int64](1)
    var ws_words = 1
    if p.nc == DS_FIRWIN:
        ws_words = n_out + 1
    elif p.nc == DS_IIR:
        ws_words = iir_ws_words(p.p0)
    elif p.nc == DS_SOSFILT_ZI:
        ws_words = 3 * p.p0
    elif p.nc == DS_ZPK2TF:
        ws_words = (p.p0 + 1) * zpk2tf_ws_words(p.p1, p.p2)
    elif p.nc == DS_ZPK2SOS:
        ws_words = zpk2sos_ws_words(p.p0, p.p1)
    var ws = ctx.enqueue_create_buffer[DType.uint64](max(ws_words, 1))
    var has_status = p.nc == DS_IIR or p.nc == DS_LFILTER_ZI or p.nc == DS_SOSFILT_ZI or p.nc == DS_ZPK2SOS
    # lane new-signal: 'dpss' is the whole first Slepian taper (signal/device/dpss_device.mojo), never a point formula
    var dpss_win = (p.nc == DS_WINDOW or p.nc == DS_FIRWIN) and p.p0 == WIN_DPSS
    var hold = List[DeviceBuffer[DType.uint64]]()
    if p.nc == DS_WINDOW:
        design_window_into(ctx, p.p0, UInt64(p.w19), UInt64(p.w20), p.p1, p.p2, n_out, p.p3 != 0, y, ws, hold)
    elif p.nc == DS_FIRWIN:
        ctx.enqueue_function[design_fir_tap_kernel](
            Int32(n_out), x.unsafe_ptr(), Int32(p.n), Int32(WIN_BOXCAR if dpss_win or given_win else p.p0), UInt64(p.w19),
            UInt64(p.w20), Int32(p.p1), Int32(p.p2), y.unsafe_ptr(), Int32(1 if p.w21 == 0 else 0),
            grid_dim=_grid(n_out), block_dim=_TPB,
        )
        if dpss_win:
            # scipy's `h *= get_window(('dpss', NW), numtaps, fftbins=False)` (signal/host/design_host.mojo's order;
            # lane w671: periodic for a 'dpss_periodic' name, w21 = 1)
            var win = ctx.enqueue_create_buffer[DType.uint64](max(n_out, 1))
            var spare = ctx.enqueue_create_buffer[DType.uint64](1)
            dpss_device_into(ctx, n_out, UInt64(p.w19), 1, DPSS_NORM_APPROXIMATE, p.w21 == 0, False, win, spare, hold)
            ctx.enqueue_function[design_win_mul_kernel](
                Int32(n_out), win.unsafe_ptr(), y.unsafe_ptr(), grid_dim=_grid(n_out), block_dim=_TPB,
            )
            hold.append(win^)
            hold.append(spare^)
        elif given_win:
            var after: DW = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            ctx.enqueue_function[design_win_mul_kernel](
                Int32(n_out), after.unsafe_offset(p.n), y.unsafe_ptr(), grid_dim=_grid(n_out), block_dim=_TPB,
            )
        if p.p3 != 0:
            var g: DW = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var s: DW = g.unsafe_offset(n_out)
            ctx.enqueue_function[design_fir_gain_kernel](
                Int32(n_out), x.unsafe_ptr(), y.unsafe_ptr(), g, grid_dim=_grid(n_out), block_dim=_TPB,
            )
            ctx.enqueue_function[design_fir_sum_kernel](Int32(n_out), g, s, grid_dim=1, block_dim=1)
            ctx.enqueue_function[design_fir_divide_kernel](
                Int32(n_out), s, y.unsafe_ptr(), grid_dim=_grid(n_out), block_dim=_TPB,
            )
    elif p.nc == DS_IIR:
        ctx.enqueue_function[design_iir_kernel](
            Int32(p.p0), x.unsafe_ptr(), Int32(p.n), UInt64(p.w19), UInt64(p.w20), Int32(p.p1), Int32(p.p3),
            Int32(p.p2), Int32(p.w21), y.unsafe_ptr(), ws.unsafe_ptr(), status.unsafe_ptr(), grid_dim=1, block_dim=1,
        )
    elif p.nc == DS_LFILTER_ZI:
        ctx.enqueue_function[design_lzi_kernel](
            x.unsafe_ptr(), Int32(p.p0), Int32(p.p1), y.unsafe_ptr(), status.unsafe_ptr(), grid_dim=1, block_dim=1,
        )
    elif p.nc == DS_ZPK2TF:
        ctx.enqueue_function[design_zpk2tf_kernel](
            x.unsafe_ptr(), Int32(p.p0), Int32(p.p1), Int32(p.p2), Int32(p.p3), y.unsafe_ptr(), ws.unsafe_ptr(),
            grid_dim=_grid(p.p0 + 1), block_dim=_TPB,
        )
    elif p.nc == DS_ZPK2SOS:
        ctx.enqueue_function[design_zpk2sos_kernel](
            x.unsafe_ptr(), Int32(p.p0), Int32(p.p1), Int32(p.p2), Int32(p.p3), y.unsafe_ptr(), ws.unsafe_ptr(),
            status.unsafe_ptr(), grid_dim=1, block_dim=1,
        )
    elif p.nc == DS_SOS2TF:
        ctx.enqueue_function[design_sos2tf_kernel](
            x.unsafe_ptr(), Int32(p.p0), y.unsafe_ptr(), grid_dim=1, block_dim=2,
        )
    else:
        var nsec = p.p0
        var ratio: DW = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var sstat: DW = ratio.unsafe_offset(nsec)
        var scale: DW = ratio.unsafe_offset(2 * nsec)
        ctx.enqueue_function[design_szi_section_kernel](
            Int32(nsec), x.unsafe_ptr(), y.unsafe_ptr(), ratio, sstat, grid_dim=_grid(nsec), block_dim=_TPB,
        )
        ctx.enqueue_function[design_szi_scales_kernel](
            Int32(nsec), ratio, sstat, scale, status.unsafe_ptr(), grid_dim=1, block_dim=1,
        )
        ctx.enqueue_function[design_szi_scale_kernel](
            Int32(nsec), scale, y.unsafe_ptr(), status.unsafe_ptr(), grid_dim=_grid(nsec), block_dim=_TPB,
        )
    # (a recursive design's words begin with its counts: the caller publishes the fields it copies out of them)
    if not (stays and p.nc == DS_IIR):
        answer_land(ctx, y, p.y, n_out, stays, FN_F64)
    var status_out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p.zf)
    if has_status:
        ctx.enqueue_copy(dst_ptr=status_out, src_buf=status)
    ctx.synchronize()
    if not has_status:
        status_out[unsafe_offset=0] = Int64(DS_OK)
    _ = hold^  # the dpss workspaces, drained by the wait above
    _ = x^
    _ = y^
    _ = status^
    _ = ws^
