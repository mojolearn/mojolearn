# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Lomb-Scargle family on the host column (lane new-signal, 2026-12-06): signal/lombscargle.mojo's units across
the host cores, the device kernels' bodies (signal/device/ls_device.mojo), so every word is the device's.
  preparation    one unit (serial by nature: fixed-order sums)
  periodogram    one unit per frequency (independent)
  model          the fit at the one frequency (one unit), then one unit per fit time
  FAP            one unit per power value
No accelerator import. No module state."""
from core.host_parallel import host_parallelize
from core.d64_words import D64
from signal.design_words import DW
from signal.lombscargle import (
    LS_SCAL_WORDS, LS_SCAL_Y, ls_prep, ls_freq_unit, ls_fit, ls_model_point, ls_model_offset, ls_gamma,
    ls_fap_point, ls_fap_scalars,
)

comptime LS_CHUNK = 64

comptime LS_OP_PERIODOGRAM = 0
comptime LS_OP_MODEL = 1
comptime LS_OP_FAP = 2


@always_inline
def _tasks(total: Int, per: Int) -> Int:
    return max((total + per - 1) // per, 0)


@always_inline
def _dw(addr: Int) -> DW:
    return DW(unsafe_from_address=addr)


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


def ls_run_host(req: LsRequest):
    """RUN of one Lomb-Scargle request on the host column."""
    var n = req.n
    var ws = List[UInt64](length=max(3 * n + LS_SCAL_WORDS, 1), fill=0)
    var w = _dw(Int(ws.unsafe_ptr()))
    var yc = w + n
    var wy = w + 2 * n
    var scal = w + 3 * n
    var x = _dw(req.x)
    # the FAP reads no y: the preparation's y pass runs over x (never read for the FAP's scalars)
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

        host_parallelize(ftask, _tasks(nfreq, LS_CHUNK))
    elif req.op == LS_OP_MODEL:
        var fit = ls_fit(req.freq, x, w, wy, n, unit, floating, scal[LS_SCAL_Y])
        var off = ls_model_offset(fit, floating, req.precenter, scal)
        var tf = _dw(req.t_fit)
        var freq = req.freq
        var n_fit = req.n_fit

        def mtask(c: Int) {imm tf, imm freq, imm unit, imm fit, imm off, imm dst, imm n_fit}:
            for i in range(c * LS_CHUNK, min((c + 1) * LS_CHUNK, n_fit)):  # the task's fit times
                ls_model_point(i, freq, tf, unit, fit, off, dst)

        host_parallelize(mtask, _tasks(n_fit, LS_CHUNK))
    else:
        var sc = ls_fap_scalars(req.fmax, unit, scal)
        var w_eff = sc[0]
        var n_eff = sc[1]
        var gam = ls_gamma(n - 1)
        var pw = _dw(req.power)
        var n_power = req.n_power
        var method = req.method

        def ptask(c: Int) {imm pw, imm n, imm method, imm w_eff, imm n_eff, imm gam, imm dst, imm n_power}:
            for i in range(c * LS_CHUNK, min((c + 1) * LS_CHUNK, n_power)):  # the task's power values
                dst[i] = ls_fap_point(pw[i], n, method, w_eff, n_eff, gam)

        host_parallelize(ptask, _tasks(n_power, LS_CHUNK))
    _ = len(ws)  # read by the tasks above
