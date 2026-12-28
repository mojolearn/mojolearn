# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal designs on the host column (lane gpu-owed-2, 2026-12-02): signal/design_words.mojo's units across the
host cores, the device kernels' bodies (signal/device/design_device.mojo), so every word is the device's.

  window, firwin     the points / taps in chunks of DESIGN_CHUNK across the cores; firwin's scale: the gain terms
                     across the cores, their ascending sum (one unit), the division across the cores
  butter, cheby1,
  cheby2             one unit per design (serial by nature: zpk2sos pairs one section at a time)
  lfilter_zi         one unit (serial by nature: the closed form's recurrence)
  sosfilt_zi         the sections across the cores, the running gain product (one unit), the scales across the cores
The door's filters (filtfilt's initial states, resample_poly's FIR, the spectral windows) call the same functions
through signal/design.mojo. No accelerator import. No module state."""
from core.host_parallel import host_parallelize
from core.d64_words import ddiv, dmul
from signal.windows import WIN_DPSS, WIN_BOXCAR, WIN_GIVEN
from signal.dpss import DPSS_NORM_APPROXIMATE
from signal.host.dpss_host import dpss_host
from signal.design_words import (
    DW, DS_OK, win_value_unit, fir_tap_unit, fir_scale_frequency, fir_gain_unit, fir_gain_sum, iir_unit,
    iir_ws_words, iir_out_words, lzi_unit, szi_section_unit, szi_scales, szi_scale_unit, zpk2tf_unit,
    zpk2tf_ws_words, zpk2sos_unit, zpk2sos_ws_words, sos2tf_unit,
)
from signal.sig_plan import (
    SigProgram, DS_WINDOW, DS_FIRWIN, DS_IIR, DS_LFILTER_ZI, DS_SOSFILT_ZI, DS_ZPK2TF, DS_ZPK2SOS, DS_SOS2TF,
)

#: points (taps, sections) per host task
comptime DESIGN_CHUNK = 256
#: One window point's operations (`win_value_unit`): the dearest formulas are five cosines or two Bessel series, the
#: cheapest a few steps. A D64 operation on the host is the binary64 unit's (signal/host/dpss_host.mojo, THE STAGES' WORK).
comptime _WINDOW_WORK = 192


@always_inline
def _tasks(total: Int) -> Int:
    return max((total + DESIGN_CHUNK - 1) // DESIGN_CHUNK, 1)


@always_inline
def _dw(addr: Int) -> DW:
    return DW(unsafe_from_address=addr)


def design_window_host(code: Int, p0: UInt64, p1: UInt64, count: Int, center_none: Bool, length: Int, sym: Bool,
                       dst: DW):
    """The `length` window points into dst. 'dpss' (lane new-signal) is the whole first Slepian taper
    (signal/host/dpss_host.mojo: scipy's dpss(M, NW, sym=sym), Kmax None, norm 'approximate'); every other window
    is its point formula. One compare per call for the existing windows."""
    if code == WIN_DPSS:
        dpss_host(length, p0, 1, DPSS_NORM_APPROXIMATE, sym, False, dst, dst)
        return

    def task(c: Int) {imm code, imm p0, imm p1, imm count, imm center_none, imm length, imm sym, imm dst}:
        for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, length)):  # the task's points
            dst[unsafe_offset=i] = win_value_unit(i, code, p0, p1, count, center_none, length, sym)

    host_parallelize(task, _tasks(length), _WINDOW_WORK * length)


def design_firwin_host(numtaps: Int, edges: DW, ne: Int, code: Int, p0: UInt64, p1: UInt64, count: Int,
                       center_none: Bool, scale: Bool, dst: DW, sym: Bool):
    """firwin's numtaps taps into dst (the edges already in band order: signal/design.mojo `firwin_edges`). A 'dpss'
    window (lane new-signal): the band sums with the boxcar (h x 1.0, exact) then times the whole taper
    (get_window(('dpss', NW), numtaps, fftbins=False)), scipy's `h *= win` in its order. `sym` is False only for a
    '_periodic' window name (lane w671: SciPy's get_window suffix); a value passed down, nothing more per tap.
    WIN_GIVEN (lane w783): the window's numtaps points follow the ne edges, and multiply the band sums as the taper does."""
    var dpss_win = code == WIN_DPSS
    var whole = dpss_win or code == WIN_GIVEN
    var unit_code = WIN_BOXCAR if whole else code

    def taps(c: Int) {imm numtaps, imm edges, imm ne, imm unit_code, imm p0, imm p1, imm count, imm center_none,
                      imm dst, imm sym}:
        for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, numtaps)):  # the task's taps
            dst[unsafe_offset=i] = fir_tap_unit(i, numtaps, edges, ne, unit_code, p0, p1, count, center_none, sym)

    # a band edge is a sinc and its two products
    host_parallelize(taps, _tasks(numtaps), numtaps * (48 * ne + (8 if whole else _WINDOW_WORK)))
    if whole:
        var win = List[UInt64](length=max(numtaps, 1) if dpss_win else 0, fill=0)
        var wp = edges.unsafe_offset(ne)
        if dpss_win:
            wp = _dw(Int(win.unsafe_ptr()))
            dpss_host(numtaps, p0, 1, DPSS_NORM_APPROXIMATE, sym, False, wp, wp)

        def times(c: Int) {imm numtaps, imm dst, imm wp}:
            for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, numtaps)):  # the task's taps
                dst[unsafe_offset=i] = dmul(dst[unsafe_offset=i], wp[unsafe_offset=i])

        host_parallelize(times, _tasks(numtaps), 2 * numtaps)
        _ = len(win)
    if not scale:
        return
    var g = List[UInt64](length=numtaps, fill=0)
    var gp = _dw(Int(g.unsafe_ptr()))
    var sf = fir_scale_frequency(edges)

    def gains(c: Int) {imm numtaps, imm dst, imm gp, imm sf}:
        for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, numtaps)):  # the task's taps
            gp[unsafe_offset=i] = fir_gain_unit(i, numtaps, dst, sf)

    host_parallelize(gains, _tasks(numtaps), 40 * numtaps)
    var s = fir_gain_sum(gp, numtaps)

    def divide(c: Int) {imm numtaps, imm dst, imm s}:
        for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, numtaps)):  # the task's taps
            dst[unsafe_offset=i] = ddiv(dst[unsafe_offset=i], s)

    host_parallelize(divide, _tasks(numtaps), 8 * numtaps)
    _ = len(g)


def design_iir_host(order: Int, wn0: UInt64, wn1: UInt64, nwn: Int, rp: UInt64, rs: UInt64, btype: Int,
                    analog: Bool, ftype: Int, form: Int, dst: DW):
    """One butter / cheby1 / cheby2 design into dst (signal/design_words.mojo `iir_out_words`)."""
    var ws = List[UInt64](length=iir_ws_words(order), fill=0)
    iir_unit(order, wn0, wn1, nwn, rp, rs, btype, analog, ftype, form, dst, _dw(Int(ws.unsafe_ptr())))
    _ = len(ws)


def design_lzi_host(b: DW, lb: Int, a: DW, la: Int, dst: DW) -> Int:
    """lfilter_zi into dst; the status word."""
    return lzi_unit(b, lb, a, la, dst)


def design_szi_host(sos: DW, nsec: Int, dst: DW) -> Int:
    """sosfilt_zi of nsec sections into dst (nsec x 2 words); the status word."""
    var ws = List[UInt64](length=3 * nsec, fill=0)
    var ratio = _dw(Int(ws.unsafe_ptr()))
    var status = ratio.unsafe_offset(nsec)
    var scale = ratio.unsafe_offset(2 * nsec)

    def sections(c: Int) {imm nsec, imm sos, imm dst, imm ratio, imm status}:
        for s in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, nsec)):  # the task's sections
            szi_section_unit(s, sos, dst, ratio, status)

    host_parallelize(sections, _tasks(nsec), 128 * nsec)  # an lfilter_zi of three taps and two sums
    var st = szi_scales(nsec, ratio, status, scale)
    if st == DS_OK:

        def scales(c: Int) {imm nsec, imm scale, imm dst}:
            for s in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, nsec)):  # the task's sections
                szi_scale_unit(s, scale, dst)

        host_parallelize(scales, _tasks(nsec), 4 * nsec)
    _ = len(ws)
    return st


def design_run_host(p: SigProgram) raises:
    """RUN of a SIG_OP_DESIGN program on the host column (signal/sig_plan.mojo DESIGN)."""
    # iir_unit defines every one of its `iir_out_words` (lane w70-signal), so the output must hold them all: refused
    # before any write, the device driver's same rule (lane w70a-signal). Once per program.
    if p.nc == DS_IIR and p.n_out < iir_out_words(p.p0, p.w21):
        raise Error("RuntimeError: x_signal: design program outside its shapes")
    var dst = _dw(p.y)
    var inp = _dw(p.x if p.x != 0 else p.y)
    var status = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p.zf)
    status[unsafe_offset=0] = Int64(DS_OK)
    if p.nc == DS_WINDOW:
        design_window_host(p.p0, UInt64(p.w19), UInt64(p.w20), p.p1, p.p2 != 0, p.n_out, p.p3 != 0, dst)
    elif p.nc == DS_FIRWIN:
        design_firwin_host(p.n_out, inp, p.n, p.p0, UInt64(p.w19), UInt64(p.w20), p.p1, p.p2 != 0, p.p3 != 0, dst,
                           p.w21 == 0)
    elif p.nc == DS_IIR:
        design_iir_host(p.p0, inp[unsafe_offset=0], inp[unsafe_offset=1] if p.n > 1 else inp[unsafe_offset=0], p.n, UInt64(p.w19), UInt64(p.w20), p.p1,
                        p.p3 != 0, p.p2, p.w21, dst)
        status[unsafe_offset=0] = Int64(dst[unsafe_offset=0])
    elif p.nc == DS_LFILTER_ZI:
        status[unsafe_offset=0] = Int64(design_lzi_host(inp, p.p0, inp.unsafe_offset(p.p0), p.p1, dst))
    elif p.nc == DS_ZPK2TF:
        # lane w530-t15: one unit per numerator row and one for the denominator (signal/design_words.mojo)
        var rows = p.p0
        var nz = p.p1
        var np = p.p2
        var nk = p.p3
        var ws = List[UInt64](length=(rows + 1) * zpk2tf_ws_words(nz, np), fill=0)
        var wp = _dw(Int(ws.unsafe_ptr()))

        def tf_task(c: Int) {imm inp, imm rows, imm nz, imm np, imm nk, imm dst, imm wp}:
            for u in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, rows + 1)):  # the task's polynomials
                zpk2tf_unit(u, inp, rows, nz, np, nk, dst, wp)

        host_parallelize(tf_task, _tasks(rows + 1), 8 * (rows * nz * nz + np * np + 1))  # a polynomial of n
        # roots is n^2 / 2 complex products, each with its sum
        _ = len(ws)
    elif p.nc == DS_ZPK2SOS:
        # lane w530-t15: one unit (serial by nature: each pairing reads the roots the last one left)
        var ws = List[UInt64](length=zpk2sos_ws_words(p.p0, p.p1), fill=0)
        status[unsafe_offset=0] = Int64(zpk2sos_unit(inp, p.p0, p.p1, p.p2, p.p3 != 0, dst, _dw(Int(ws.unsafe_ptr()))))
        _ = len(ws)
    elif p.nc == DS_SOS2TF:
        # lane w530-t15: b and a, one unit each
        var nsec = p.p0

        def ba_task(c: Int) {imm inp, imm nsec, imm dst}:
            sos2tf_unit(c, inp, nsec, dst)

        host_parallelize(ba_task, 2, 24 * nsec * nsec)  # two polynomials, 2 s words of three taps at section s
    else:
        status[unsafe_offset=0] = Int64(design_szi_host(inp, p.p0, dst))
