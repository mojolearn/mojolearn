# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Lomb-Scargle family on the host column (lane new-signal, 2026-12-06): signal/lombscargle.mojo's units across
the host cores, the device kernels' bodies (signal/device/ls_device.mojo), so every word is the device's.
  preparation    one unit (serial by nature: fixed-order sums)
  periodogram    one unit per frequency (independent)
  model          the fit at the one frequency (one unit, its words after the scalars), then one unit per fit time
  FAP            one unit per power value
No accelerator import. No module state."""
from core.host_parallel import host_parallelize
from core.d64_math import D64_PI
from core.d64_words import D64, dv
from signal.design_words import (
    DW, LS_FAP_BOOTSTRAP, LS_NORM_FAP_LOG, LS_NORM_FAP_MODEL, LS_NORM_FAP_PSD, LS_NORM_FAP_STANDARD,
)
from signal.host.ls_bootstrap_host import _dw, ls_bootstrap_host
from signal.lombscargle import (
    LS_SCAL_WORDS, LS_FIT_WORDS, ls_prep, ls_freq_unit, ls_model_fit_unit, ls_model_point, ls_fap_point,
    ls_fap_scal_unit, LS_SCAL_TMAX, LS_SCAL_TMIN, LS_UNIT_CYCLES,
)
from signal.ls_bootstrap import LsBootPlan

comptime LS_CHUNK = 64

comptime LS_OP_PERIODOGRAM = 0
comptime LS_OP_MODEL = 1
comptime LS_OP_FAP = 2


@always_inline
def _tasks(total: Int, per: Int) -> Int:
    return max((total + per - 1) // per, 0)


struct LsRequest(Copyable, Movable):
    """One Lomb-Scargle call (signal/spectral_entry.mojo): float64 words by address. x, y (absent for the FAP),
    weights (0: none); freqs (periodogram) / the one frequency (model, in `freq`) / power and fmax (FAP); the output
    words; the settings."""
    var op: Int
    var x: Int
    var y: Int
    var weights: Int
    var n: Int
    var freqs: Int
    var nfreq: Int
    var freq: D64
    var t_fit: Int
    var n_fit: Int
    var power: Int
    var n_power: Int
    var fmax: D64
    var dst: Int
    var unit: Int
    var norm: Int
    var precenter: Bool
    var floating: Bool
    var method: Int
    var fap_norm: Int  # the FAP's LS_NORM_FAP_*; its bootstrap's replicates and seed
    var boots: Int
    var seed: Int
    #: lane w910, the device column alone: which words lie on the device. Bit 0 x, 1 y, 2 the frequencies / times / powers,
    #: 3 the weights, 4 the output
    var there: Int

    def __init__(out self):
        self.op = LS_OP_PERIODOGRAM
        self.x = 0
        self.y = 0
        self.weights = 0
        self.n = 0
        self.freqs = 0
        self.nfreq = 0
        self.freq = 0
        self.t_fit = 0
        self.n_fit = 0
        self.power = 0
        self.n_power = 0
        self.fmax = 0
        self.dst = 0
        self.unit = 0
        self.norm = 0
        self.precenter = False
        self.floating = False
        self.method = 0
        self.fap_norm = 0
        self.boots = 0
        self.seed = 0
        self.there = 0


def _fap_powers[NORM: Int](req: LsRequest, fw: DW, dst: DW) raises:
    """The false-alarm probabilities of the call's powers in one normalization, from the per-call words `fw`."""
    var n = req.n
    var w_eff = fw[unsafe_offset=0]
    var n_eff = fw[unsafe_offset=1]
    var gam = fw[unsafe_offset=2]
    var pw = _dw(req.power)
    var n_power = req.n_power
    var method = req.method

    def ptask(c: Int) {imm pw, imm n, imm method, imm w_eff, imm n_eff, imm gam, imm dst, imm n_power}:
        for i in range(c * LS_CHUNK, min((c + 1) * LS_CHUNK, n_power)):  # the task's power values
            dst[unsafe_offset=i] = ls_fap_point[NORM](pw[unsafe_offset=i], n, method, w_eff, n_eff, gam)

    host_parallelize(ptask, _tasks(n_power, LS_CHUNK), 512 * n_power)


def ls_run_host(req: LsRequest) raises:
    """RUN of one Lomb-Scargle request on the host column."""
    var n = req.n
    var ws = List[UInt64](length=max(3 * n + LS_SCAL_WORDS + LS_FIT_WORDS, 1), fill=0)
    var w = _dw(Int(ws.unsafe_ptr()))
    var yc = w.unsafe_offset(n)
    var wy = w.unsafe_offset(2 * n)
    var scal = w.unsafe_offset(3 * n)
    var x = _dw(req.x)
    # the FAP (but for its bootstrap) reads no y: the preparation's y pass runs over x (never read for the FAP's scalars)
    var y = _dw(req.y if req.y != 0 else req.x)
    ls_prep(x, y, _dw(req.weights if req.weights != 0 else req.x), req.weights != 0, req.op == LS_OP_FAP, n,
            req.precenter, req.floating, w, yc, wy, scal)
    var dst = _dw(req.dst)
    var unit = req.unit
    var floating = req.floating
    if req.op == LS_OP_PERIODOGRAM:
        var fq = _dw(req.freqs)
        var nfreq = req.nfreq
        var norm = req.norm

        def ftask(c: Int) {imm fq, imm x, imm w, imm wy, imm n, imm unit, imm floating, imm norm, imm scal, imm dst,
                           imm nfreq}:
            for j in range(c * LS_CHUNK, min((c + 1) * LS_CHUNK, nfreq)):  # the task's frequencies
                ls_freq_unit(j, fq, x, w, wy, n, unit, floating, norm, scal, dst)

        host_parallelize(ftask, _tasks(nfreq, LS_CHUNK), 128 * nfreq * n)
    elif req.op == LS_OP_MODEL:
        var fw = scal.unsafe_offset(LS_SCAL_WORDS)
        ls_model_fit_unit(req.freq, x, w, wy, n, unit, floating, req.precenter, scal, fw)
        var tf = _dw(req.t_fit)
        var freq = req.freq
        var n_fit = req.n_fit

        def mtask(c: Int) {imm tf, imm freq, imm unit, imm fw, imm dst, imm n_fit}:
            for i in range(c * LS_CHUNK, min((c + 1) * LS_CHUNK, n_fit)):  # the task's fit times
                ls_model_point(i, freq, tf, unit, fw, dst)

        host_parallelize(mtask, _tasks(n_fit, LS_CHUNK), 256 * n_fit)
    elif req.method == LS_FAP_BOOTSTRAP:
        var fmax = dv(req.fmax) if unit == LS_UNIT_CYCLES else dv(req.fmax) / (2.0 * dv(D64_PI))
        var plan = LsBootPlan(n, fmax, dv(scal[unsafe_offset=LS_SCAL_TMIN]), dv(scal[unsafe_offset=LS_SCAL_TMAX]), req.boots, req.seed)
        ls_bootstrap_host(plan, x, y, _dw(req.weights if req.weights != 0 else req.x), req.weights != 0, req.fap_norm,
                          _dw(req.power), req.n_power, dst)
    else:
        var fw = scal.unsafe_offset(LS_SCAL_WORDS)
        ls_fap_scal_unit(req.fmax, unit, n, req.fap_norm, scal, fw)
        if req.fap_norm == LS_NORM_FAP_STANDARD:
            _fap_powers[LS_NORM_FAP_STANDARD](req, fw, dst)
        elif req.fap_norm == LS_NORM_FAP_MODEL:
            _fap_powers[LS_NORM_FAP_MODEL](req, fw, dst)
        elif req.fap_norm == LS_NORM_FAP_LOG:
            _fap_powers[LS_NORM_FAP_LOG](req, fw, dst)
        else:
            _fap_powers[LS_NORM_FAP_PSD](req, fw, dst)
    _ = len(ws)  # read by the tasks above
