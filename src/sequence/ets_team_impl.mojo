# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed body (lane thin-neural: moved word for word out of the Python
door `providers/python/sequence_ets_team_pyapi.mojo`; addresses and parameters as the door's
`py_ints` / `py_f64s` lists) of the GPU binding's ETS entry over one block per series
(sequence/ets_team.mojo; Apple FAST, `-D MOJOLEARN_ETS_TEAM`): `ets_py`'s
contract (providers/python/sequence_pyapi.mojo) for ETS(A, A|Ad, N). The fit is one group
launch (sliced on Apple only where the command-buffer bound needs it,
`providers/python/sequence_fit_team_pyapi.mojo::_run_team`) and one wait; the forecast and the
info rows come back together. Every other model, and every other build,
keeps `ets_py`."""

from sequence.ets import ets_final_width
from sequence.ets_team import ets_team_priv, ets_team_shared
from sequence.exec_device import DeviceExec
from sequence.fit_team import SEQ_TEAM_TPB
from sequence.fit_team_impl import _group, _run_team, _saves, _team_budget, _zero
from sequence.ops import FP, OP_ETS, Args
from sequence.ops_impl import ETS_FAST_STALL_ITERS, ets_fit_args, fptr, ival
from x_linear.witness import Witness


def ets_team_impl(mut ex: DeviceExec, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """ets_py's contract over one block per series (ETS(A, A|Ad, N))."""
    if len(addrs) != 5 or (len(ip) != 9 and len(ip) != 10) or (len(fp) != 4 and len(fp) != 5):
        raise Error("ets: requires 5 addresses, 9 (or 10) integer and 4 (or 5) float parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var h = ival(ip, 2)
    if B < 1 or n < 4 or h < 1:
        raise Error("ets: B >= 1, n >= 4 and h >= 1")
    var Y = ex.alloc(B * n)
    ex.upload(Y, fptr(addrs[0], "y"), B * n)
    var F = ex.alloc(B * h)
    var I = ex.alloc(B * 10)
    var E = ex.alloc(B * ets_final_width(1))
    ets_team_fit(ex, Y, F, I, E, B, n, h, ival(ip, 5),
                 ets_fit_args(ival(ip, 6), fp, ival(ip, 9) if len(ip) == 10 else ETS_FAST_STALL_ITERS))
    ex.download_async(fptr(addrs[1], "forecast"), F, B * h)
    ex.download_async(fptr(addrs[2], "info"), I, B * 10)
    ex.download_async(fptr(addrs[4], "final states"), E, B * ets_final_width(1))
    ex.sync()
    return B * h


def ets_team_fit(mut ex: DeviceExec, Y: FP, F: FP, I: FP, E: FP, B: Int, n: Int, h: Int, damped: Int,
                 settings: Args) raises:
    """The team's launches of one ETS(A, A|Ad, N) fit over the B series of Y: its forecasts, info rows and final states
    into F, I and E (the executor's buffers, read after its next wait). `settings` holds the fixed settings
    (sequence/ops_impl.mojo `ets_fit_args`)."""
    var R = ets_team_priv()
    var SH = ets_team_shared()
    var G = _group(B, SH, R)
    var Sh = ex.alloc(G * SH)
    var Pv = ex.alloc(G * SEQ_TEAM_TPB * R)
    var Fl = ex.alloc(G)
    var sv = _saves(ex, G * SH, G * SEQ_TEAM_TPB * R, Sh, Pv)
    var wit = Witness(ex.ctx, G)
    var a = Args()
    a.p0 = Y
    a.p1 = F
    a.p2 = I
    a.p4 = E
    a.p5 = Sh
    a.p6 = Pv
    a.p7 = Fl
    a.i0 = n
    a.i1 = h
    a.i2 = settings.i9
    a.i4 = damped
    a.i5 = settings.i5
    a.i10 = R
    a.i11 = SH
    a.f0 = settings.f0
    a.f1 = settings.f1
    a.f2 = settings.f2
    a.f4 = settings.f4
    # a thread's two chunk walks and its prefix per evaluation, against the
    # lead's GARCH step (two evaluations per Nelder-Mead iteration)
    var L = (n + SEQ_TEAM_TPB - 1) // SEQ_TEAM_TPB
    var per_eval = 2 * L + 2 * SEQ_TEAM_TPB
    var s0 = 0
    while s0 < B:
        var g = min(G, B - s0)
        if s0 > 0:
            _zero(ex, Pv, g * SEQ_TEAM_TPB * R)
        a.i8 = s0
        a.i9 = _team_budget(g, 2 * per_eval)
        _run_team[OP_ETS](ex, a, g, Fl, wit, "ETS fit slice", Sh, Pv, g * SH, g * SEQ_TEAM_TPB * R,
                          sv[0], sv[1])
        s0 += g
