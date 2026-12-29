# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The launches of an ETS fit whose series each take the best of several models (sequence/ets_forms.mojo), over any
executor: the x_sequence glue operation XS_ETS_FORMS.

  addrs = [y (B, n), forecast (B, h) out, info (B, 10) out, seasonal states (B, m) out, final states (B, 2 + m) out];
  ip = [B, n, h, fixed mask, m, FAST stop iterations (-1: the build's), C, the C candidates' forms];
  fp = [alpha, beta, phi, gamma] or with the FAST stop's relative drop.

One upload; every candidate's fits; one launch that chooses; one wait and the chosen rows' downloads. Nothing comes to
the host between a fit and the choice; a season too long for a thread's registers is fitted in slices
(sequence/ets_wide_impl.mojo), each few of which send one word back. The device image runs ETS(A, A | Ad, N) on its team
(sequence/xseq_glue_device.mojo), between the same open and close."""
from core.host_predict_threads import host_list_ptr
from sequence.exec_trait import Exec
from sequence.ets import ets_final_width, ets_scratch
from sequence.ets_forms import (
    ETS_TREND_M, OP_ETS_FORMS, OP_ETS_FORMS_MT, OP_ETS_SELECT, ets_form_damped, ets_form_own_launch, ets_form_trend,
)
from sequence.ets_wide import ets_wide_applies
from sequence.ets_wide_impl import ets_wide_fits
from sequence.ops import FP, OP_ETS, Args
from sequence.ops_args import fptr, ival
from sequence.ops_impl import ETS_FAST_STALL_ITERS, ets_fit_args

#: the most scratch floats one launch of candidates holds (256 MiB): a launch takes as many candidates as fit, at least
#: one (whose scratch is what the same model's own fit takes)
comptime ETS_FORMS_SCRATCH = 1 << 26


struct EtsFormsPlan(Movable):
    """One call's sizes, forms and executor buffers (the executor owns every buffer until it ends)."""
    var B: Int
    var n: Int
    var h: Int
    var m: Int
    var forms: List[Int]
    var settings: Args
    var y: FP
    var forecasts: FP
    var infos: FP
    var states: FP
    var finals: FP

    def __init__(out self, var forms: List[Int], settings: Args, B: Int, n: Int, h: Int, m: Int):
        self.B = B
        self.n = n
        self.h = h
        self.m = m
        self.forms = forms^
        self.settings = settings
        self.y = settings.p0
        self.forecasts = settings.p0
        self.infos = settings.p0
        self.states = settings.p0
        self.finals = settings.p0

    def forecast(self, c: Int) -> FP:
        """Candidate c's forecasts [B, h]."""
        return self.forecasts.unsafe_offset(c * self.B * self.h)

    def info(self, c: Int) -> FP:
        """Candidate c's info rows [B, 10]."""
        return self.infos.unsafe_offset(c * self.B * 10)

    def final(self, c: Int) -> FP:
        """Candidate c's final states."""
        return self.finals.unsafe_offset(c * self.B * ets_final_width(self.m))


def ets_forms_open[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> EtsFormsPlan:
    """The request's checks, its buffers and the series on the executor."""
    if len(addrs) != 5 or len(ip) < 8 or len(ip) != 7 + ival(ip, 6) or (len(fp) != 4 and len(fp) != 5):
        raise Error("ets forms: requires 5 addresses, 7 integers with the candidates after them and 4 (or 5) floats")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var h = ival(ip, 2)
    var m = ival(ip, 4)
    if B < 1 or n < 4 or h < 1 or m < 1 or (m > 1 and n <= m):
        raise Error("ets forms: B >= 1, n >= 4, h >= 1 and a season of m >= 1 below n")
    var forms = List[Int]()
    for c in range(ival(ip, 6)):  # small-loop(the candidates)
        var form = ival(ip, 7 + c)
        if form < 0 or form >= 36:
            raise Error("ets forms: a candidate is a form of 0 .. 35")
        forms.append(form)
    var C = len(forms)
    var stop = ival(ip, 5)
    var plan = EtsFormsPlan(forms^, ets_fit_args(ival(ip, 3), fp, stop if stop >= 0 else ETS_FAST_STALL_ITERS), B, n, h, m)
    plan.y = ex.alloc(B * n)
    ex.upload(plan.y, fptr(addrs[0], "y"), B * n)
    plan.forecasts = ex.alloc(C * B * h)
    plan.infos = ex.alloc(C * B * 10)
    plan.states = ex.alloc(C * B * m)
    plan.finals = ex.alloc(C * B * ets_final_width(m))
    return plan^


def ets_forms_own_fit[E: Exec](mut ex: E, plan: EtsFormsPlan, c: Int, scratch: FP) raises:
    """Candidate c, ETS(A, A | Ad, N), as that model's own fit launches it. `scratch`: B x ets_scratch(n, 1) floats."""
    var a = plan.settings
    a.p0 = plan.y
    a.p1 = plan.forecast(c)
    a.p2 = plan.info(c)
    a.p4 = plan.states
    a.p5 = plan.final(c)
    a.i0 = plan.n
    a.i1 = plan.h
    a.i2 = 0
    a.i3 = 1
    a.i4 = 1 if ets_form_damped(plan.forms[c]) else 0
    a.i6 = 0
    a.i7 = 1
    a.i8 = ets_scratch(plan.n, 1)
    a.p3 = scratch
    ex.launch[OP_ETS](a, plan.B)


def ets_forms_close[E: Exec](mut ex: E, plan: EtsFormsPlan, addrs: List[Int]) raises -> Int:
    """The other candidates' fits, the choice and the downloads. Returns B * h."""
    var B = plan.B
    var h = plan.h
    var m = plan.m
    var C = len(plan.forms)
    var a = plan.settings
    a.p0 = plan.y
    a.i0 = plan.n
    a.i1 = h
    a.i7 = m
    a.i10 = B
    var codes = List[Float32](capacity=C)
    var rows = List[Float32](capacity=2 * C)
    var multiplicative = False
    for c in range(C):  # small-loop(the candidates)
        var form = plan.forms[c]
        codes.append(Float32(form))
        multiplicative = multiplicative or ets_form_trend(form) == ETS_TREND_M
        if not ets_form_own_launch(form):
            rows.append(Float32(c))
            rows.append(Float32(form))
    var count = len(rows) // 2
    var forms = ex.alloc(C)
    ex.upload(forms, host_list_ptr(codes), C)
    if count > 0:
        var table = ex.alloc(2 * count)
        ex.upload(table, host_list_ptr(rows), 2 * count)
        a.p1 = plan.forecasts
        a.p2 = plan.infos
        a.p4 = plan.states
        a.p5 = plan.finals
        if ets_wide_applies(m):
            ets_wide_fits(ex, a, table, count)
        else:
            a.i8 = ets_scratch(plan.n, m)
            var group = min(count, max(1, ETS_FORMS_SCRATCH // (B * a.i8)))
            a.p3 = ex.alloc(group * B * a.i8)
            var at = 0
            while at < count:  # driver-loop: over the groups of candidates whose scratch fits
                var g = min(group, count - at)
                a.p6 = table.unsafe_offset(2 * at)
                if multiplicative:
                    ex.launch[OP_ETS_FORMS_MT](a, g * B)
                else:
                    ex.launch[OP_ETS_FORMS](a, g * B)
                at += g
    var s = Args()
    s.p0 = plan.y
    s.p1 = plan.forecasts
    s.p2 = plan.infos
    s.p4 = plan.states
    s.p5 = plan.finals
    s.p6 = forms
    s.p7 = ex.alloc(B * h)
    s.p8 = ex.alloc(B * 10)
    s.p9 = ex.alloc(B * m)
    s.p10 = ex.alloc(B * ets_final_width(m))
    s.i0 = plan.n
    s.i1 = h
    s.i2 = C
    s.i7 = m
    s.i10 = B
    ex.launch[OP_ETS_SELECT](s, B)
    ex.download_async(fptr(addrs[1], "forecast"), s.p7, B * h)
    ex.download_async(fptr(addrs[2], "info"), s.p8, B * 10)
    ex.download_async(fptr(addrs[3], "seasonal states"), s.p9, B * m)
    ex.download_async(fptr(addrs[4], "final states"), s.p10, B * ets_final_width(m))
    ex.sync()
    _ = len(codes)  # uploaded through their pointers above
    _ = len(rows)
    return B * h


def ets_forms_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """XS_ETS_FORMS (module note) where no executor has a team for ETS(A, A | Ad, N)."""
    var plan = ets_forms_open(ex, addrs, ip, fp)
    var scratch = plan.y  # one block for the candidates with a launch of their own (at most two), taken at the first
    var taken = False
    for c in range(len(plan.forms)):  # driver-loop: over the candidates with a launch of their own
        if ets_form_own_launch(plan.forms[c]):
            if not taken:
                scratch = ex.alloc(plan.B * ets_scratch(plan.n, 1))
                taken = True
            ets_forms_own_fit(ex, plan, c, scratch)
    return ets_forms_close(ex, plan, addrs)
