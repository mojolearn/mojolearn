# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of bioequivalence's two columns (lane cov-nf-c-gpu-bayesbe, 2026-12-01). A suite module (no `main`).

    Student's t over words   be_student_ppf(0.975, 3) is 3.182446305284263 (the table value) to 1e-9; the quantile
                             and the tail invert each other: be_student_p(t_q, df, greater) = 1 - q to 1e-10
    device column            (GPU builds) the 2x2, paired and parallel designs over three metrics through the
                             device table entry (`pd_be_device`): every table word and every refusal word equal the
                             host entry's (`pd_be_host`), bit for bit; a refused metric (a zero value) refuses on both
The hand-worked designs (the paired closed form, the 2x2 period effect, the parallel pooled variance) stay in
pharmadev/checks/nca_suite.mojo, on the host column.
"""
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.d64_words import dw, dv
from pharmadev.be_tails import be_student_ppf, be_student_p, BE_TAIL_GREATER
from pharmadev.be_bodies import PD_BE_2X2, PD_BE_PAIRED, PD_BE_PARALLEL, PD_BE_WORDS
from pharmadev.pharmadev_host_run import pd_be_host
from pharmadev.pharmadev_device_run import pd_be_device


def check_student_words() raises:
    var t = dv(be_student_ppf(dw(0.975), dw(3.0)))
    require(abs(t - 3.182446305284263) < 1e-9, "t quantile 0.975, 3 df: " + String(t))
    var p = dv(be_student_p(dw(t), dw(3.0), BE_TAIL_GREATER))
    require(abs(p - 0.025) < 1e-10, "the tail inverts the quantile: " + String(p))


struct _Be(Movable):
    var table: List[Float64]
    var err: List[Int32]

    def __init__(out self, metrics: Int):
        self.table = List[Float64](length=PD_BE_WORDS * metrics, fill=0.0)
        self.err = List[Int32](length=2 * metrics, fill=Int32(7))


def _call(device: Bool, design: Int, mut test: List[Float64], n_t: Int, mut refv: List[Float64], n_r: Int,
          mut seq: List[Int32], metrics: Int) raises -> _Be:
    """One request through the table entries' word layout (pharmadev/pharmadev_api.mojo PD_BE)."""
    var r = _Be(metrics)
    var aa: List[Int] = [Int(test.unsafe_ptr()), Int(refv.unsafe_ptr()),
                         Int(seq.unsafe_ptr()) if design == PD_BE_2X2 else 0, Int(r.table.unsafe_ptr()),
                         Int(r.err.unsafe_ptr())]
    var pp: List[Int] = [design, n_t, n_r, metrics]
    var ff: List[Float64] = [0.05, 0.8, 1.25]
    if device:
        pd_be_device(Int(aa.unsafe_ptr()), Int(pp.unsafe_ptr()), Int(ff.unsafe_ptr()))
    else:
        pd_be_host(Int(aa.unsafe_ptr()), Int(pp.unsafe_ptr()), Int(ff.unsafe_ptr()))
    _ = len(aa)
    _ = len(pp)
    _ = len(ff)
    return r^


def _same(design: Int, mut test: List[Float64], n_t: Int, mut refv: List[Float64], n_r: Int, mut seq: List[Int32],
          metrics: Int, what: String) raises:
    var h = _call(False, design, test, n_t, refv, n_r, seq, metrics)
    var d = _call(True, design, test, n_t, refv, n_r, seq, metrics)
    for i in range(len(h.table)):
        var hw = dw(h.table[i])
        var dwd = dw(d.table[i])
        require(hw == dwd, what + ": device vs host table word " + String(i))
    for i in range(len(h.err)):
        require(h.err[i] == d.err[i], what + ": device vs host refusal word " + String(i))


def check_device_column() raises:
    comptime if not CPU_COLUMN_BUILD:
        var n = 8
        var m = 3
        var test = List[Float64](length=n * m, fill=0.0)
        var refv = List[Float64](length=n * m, fill=0.0)
        for i in range(n * m):  # exact binary fractions: the same bytes everywhere
            test[i] = 60.0 + Float64((i * 37) % 81) * 0.5
            refv[i] = 70.0 + Float64((i * 53) % 61) * 0.5
        var seq: List[Int32] = [0, 1, 0, 1, 0, 1, 1, 0]
        _same(PD_BE_2X2, test, n, refv, n, seq, m, "2x2")
        _same(PD_BE_PAIRED, test, n, refv, n, seq, m, "paired")
        _same(PD_BE_PARALLEL, test, n, refv, 6, seq, m, "parallel")
        test[4] = 0.0  # metric 1 of subject 1: refused on both columns
        _same(PD_BE_2X2, test, n, refv, n, seq, m, "refusal")


def run_checks() raises:
    check_student_words()
    check_device_column()
    print("pharmadev bioequivalence: all checks passed")
