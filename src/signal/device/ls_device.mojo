# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Lomb-Scargle family on the device (lane new-signal, 2026-12-06): signal/lombscargle.mojo's units, one per
thread; the host column is signal/host/ls_host.mojo (the same units, the same words).
  ls_prep_kernel     one thread (the preparation: fixed-order sums, serial by nature; O(N) against O(N F))
  ls_freq_kernel     one thread per frequency
  ls_model_fit_kernel  one thread (the fit at the one frequency, O(N), into the workspace's fit words; stream order,
                     no round trip)
  ls_model_kernel    one thread per fit time (reads the fit words)
  ls_fap_scal_kernel one thread (W, fmax T, gamma(N - 1): once per call)
  ls_fap_kernel      one thread per power value
ONE UPLOAD of each input, ONE DOWNLOAD of the output. No module state beyond the caller's context."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64
from core.device_lent import answer_land, answer_words, lent_words
from core.member_dtypes import MEMBER_F64
from signal.design_words import (
    DW, LS_FAP_BOOTSTRAP, LS_NORM_FAP_LOG, LS_NORM_FAP_MODEL, LS_NORM_FAP_PSD, LS_NORM_FAP_STANDARD,
)
from signal.lombscargle import (
    LS_SCAL_WORDS, LS_FIT_WORDS, LS_NORM_AMPLITUDE, ls_prep, ls_freq_unit, ls_model_fit_unit, ls_model_point,
    ls_fap_point, ls_fap_scal_unit,
)
from signal.device.ls_bootstrap_device import ls_bootstrap_device
from signal.host.ls_host import LsRequest, LS_OP_PERIODOGRAM, LS_OP_MODEL, LS_OP_FAP

comptime _TPB = 128


from core.launch_words import launch_tid as _tid


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


def ls_prep_kernel(x: DW, y: DW, w_in: DW, has_w: Int32, dy_form: Int32, n: Int32, precenter: Int32,
                   floating: Int32, ws: DW):
    if _tid() == 0:
        var nn = Int(n)
        ls_prep(x, y, w_in, has_w != 0, dy_form != 0, nn, precenter != 0, floating != 0, ws, ws.unsafe_offset(nn), ws.unsafe_offset(2 * nn),
                ws.unsafe_offset(3 * nn))


def ls_freq_kernel(nfreq: Int32, fq: DW, x: DW, n: Int32, unit: Int32, floating: Int32, norm: Int32, ws: DW,
                   dst: DW):
    var j = _tid()
    if j < Int(nfreq):
        var nn = Int(n)
        ls_freq_unit(j, fq, x, ws, ws.unsafe_offset(2 * nn), nn, Int(unit), floating != 0, Int(norm), ws.unsafe_offset(3 * nn), dst)


def ls_model_fit_kernel(freq: UInt64, x: DW, n: Int32, unit: Int32, floating: Int32, precenter: Int32, ws: DW):
    """One thread: the fit at the model's frequency into the words after the scalars (`ls_model_fit_unit`)."""
    if _tid() == 0:
        var nn = Int(n)
        var scal = ws.unsafe_offset(3 * nn)
        ls_model_fit_unit(freq, x, ws, ws.unsafe_offset(2 * nn), nn, Int(unit), floating != 0, precenter != 0, scal,
                          scal.unsafe_offset(LS_SCAL_WORDS))


def ls_model_kernel(n_fit: Int32, freq: UInt64, tf: DW, n: Int32, unit: Int32, ws: DW, dst: DW):
    var i = _tid()
    if i < Int(n_fit):
        ls_model_point(i, freq, tf, Int(unit), ws.unsafe_offset(3 * Int(n)).unsafe_offset(LS_SCAL_WORDS), dst)


def ls_fap_scal_kernel(n: Int32, fmax: UInt64, unit: Int32, norm: Int32, ws: DW):
    """One thread: the false-alarm probability's per-call words (`ls_fap_scal_unit`) after the scalars."""
    if _tid() == 0:
        var scal = ws.unsafe_offset(3 * Int(n))
        ls_fap_scal_unit(fmax, Int(unit), Int(n), Int(norm), scal, scal.unsafe_offset(LS_SCAL_WORDS))


def ls_fap_kernel[NORM: Int](n_power: Int32, pw: DW, n: Int32, method: Int32, ws: DW, dst: DW):
    var i = _tid()
    if i < Int(n_power):
        var nn = Int(n)
        var fw = ws.unsafe_offset(3 * nn).unsafe_offset(LS_SCAL_WORDS)
        dst[unsafe_offset=i] = ls_fap_point[NORM](pw[unsafe_offset=i], nn, Int(method), fw[unsafe_offset=0], fw[unsafe_offset=1], fw[unsafe_offset=2])


def _fap_launch[NORM: Int](ctx: DeviceContext, req: LsRequest, mut asked: DeviceBuffer[DType.uint64],
                           mut ws: DeviceBuffer[DType.uint64], mut dst: DeviceBuffer[DType.uint64]) raises:
    """The launch over the powers in one normalization: a kernel holds that one's formulas alone."""
    ctx.enqueue_function[ls_fap_kernel[NORM]](Int32(req.n_power), asked.unsafe_ptr(), Int32(req.n), Int32(req.method),
                                              ws.unsafe_ptr(), dst.unsafe_ptr(), grid_dim=_grid(req.n_power),
                                              block_dim=_TPB)


def ls_run_device(ctx: DeviceContext, req: LsRequest) raises:
    """RUN of one Lomb-Scargle request on the device. An array `req.there` names lies there already and is read where it
    lies; an output it names stays in its own device words (lane w910; core/device_lent.mojo)."""
    var n = req.n
    var there = req.there
    var x = lent_words[DType.uint64](ctx, req.x, n, there & 1 != 0)
    # the FAP (but for its bootstrap) has no y: x's words stand in (never read for its scalars); the address is chosen, not the pointer
    # (lane nf-integrate-1, the Metal pointer-select defect)
    var y = lent_words[DType.uint64](ctx, req.y if req.y != 0 else req.x, n, there & (2 if req.y != 0 else 1) != 0)
    var wi = lent_words[DType.uint64](ctx, req.weights, n if req.weights != 0 else 0, there & 8 != 0)
    var ws = ctx.enqueue_create_buffer[DType.uint64](3 * n + LS_SCAL_WORDS + LS_FIT_WORDS)
    ctx.enqueue_function[ls_prep_kernel](x.unsafe_ptr(), y.unsafe_ptr(), wi.unsafe_ptr(), Int32(1 if req.weights != 0 else 0),
                                         Int32(1 if req.op == LS_OP_FAP else 0), Int32(n), Int32(1 if req.precenter else 0), Int32(1 if req.floating else 0),
                                         ws.unsafe_ptr(), grid_dim=1, block_dim=1)
    var out_words: Int
    var aux: DeviceBuffer[DType.uint64]
    if req.op == LS_OP_PERIODOGRAM:
        out_words = req.nfreq * (2 if req.norm == LS_NORM_AMPLITUDE else 1)
        aux = lent_words[DType.uint64](ctx, req.freqs, req.nfreq, there & 4 != 0)
    elif req.op == LS_OP_MODEL:
        out_words = req.n_fit
        aux = lent_words[DType.uint64](ctx, req.t_fit, req.n_fit, there & 4 != 0)
    else:
        out_words = req.n_power
        aux = lent_words[DType.uint64](ctx, req.power, req.n_power, there & 4 != 0)
    var dst = answer_words[DType.uint64](ctx, req.dst, out_words, there & 16 != 0)
    var fl = Int32(1 if req.floating else 0)
    if req.op == LS_OP_PERIODOGRAM:
        ctx.enqueue_function[ls_freq_kernel](Int32(req.nfreq), aux.unsafe_ptr(), x.unsafe_ptr(), Int32(n),
                                             Int32(req.unit), fl, Int32(req.norm), ws.unsafe_ptr(), dst.unsafe_ptr(),
                                             grid_dim=_grid(req.nfreq), block_dim=_TPB)
    elif req.op == LS_OP_MODEL:
        ctx.enqueue_function[ls_model_fit_kernel](req.freq, x.unsafe_ptr(), Int32(n), Int32(req.unit), fl,
                                                  Int32(1 if req.precenter else 0), ws.unsafe_ptr(), grid_dim=1,
                                                  block_dim=1)
        ctx.enqueue_function[ls_model_kernel](Int32(req.n_fit), req.freq, aux.unsafe_ptr(), Int32(n), Int32(req.unit),
                                              ws.unsafe_ptr(), dst.unsafe_ptr(), grid_dim=_grid(req.n_fit),
                                              block_dim=_TPB)
    elif req.method == LS_FAP_BOOTSTRAP:
        ls_bootstrap_device(ctx, req, x, y, wi, aux, ws, dst)
    else:
        ctx.enqueue_function[ls_fap_scal_kernel](Int32(n), req.fmax, Int32(req.unit), Int32(req.fap_norm), ws.unsafe_ptr(),
                                                 grid_dim=1, block_dim=1)
        if req.fap_norm == LS_NORM_FAP_STANDARD:
            _fap_launch[LS_NORM_FAP_STANDARD](ctx, req, aux, ws, dst)
        elif req.fap_norm == LS_NORM_FAP_MODEL:
            _fap_launch[LS_NORM_FAP_MODEL](ctx, req, aux, ws, dst)
        elif req.fap_norm == LS_NORM_FAP_LOG:
            _fap_launch[LS_NORM_FAP_LOG](ctx, req, aux, ws, dst)
        else:
            _fap_launch[LS_NORM_FAP_PSD](ctx, req, aux, ws, dst)
    answer_land[DType.uint64](ctx, dst, req.dst, out_words, there & 16 != 0, MEMBER_F64)  # (each word one float64)
    ctx.synchronize()
    _ = x^
    _ = y^
    _ = wi^
    _ = ws^
    _ = aux^
    _ = dst^
