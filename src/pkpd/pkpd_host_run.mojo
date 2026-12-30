# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the pharmacometrics numerics (lane pk-ode-1): every unit (matrix, (matrix, time) pair or
subject) is independent, so the units are split into contiguous ranges across the host cores (`host_parallelize`,
the caller's floating-point environment on every task) and each task runs the same unit bodies the device kernels
run (pkpd/kernels.mojo). The words do not depend on the split."""
from std.sys.info import num_physical_cores
from core.host_parallel import host_parallelize
from pkpd.codes import (
    PK_MMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_REC_F, PK_REC_I,
    PK_METHOD_RK45_TANGENT, PK_METHOD_BDF_TANGENT, PK_METHOD_EXPM_TANGENT, PK_TANGENT_PIV,
)
from pkpd.records import pk_pack_records
from pkpd.expm_bodies import pk_expm_ws_words
from pkpd.engine import PkOptions, pk_engine_words
from pkpd.units import pk_expm_unit, pk_expm_affine_unit, pk_sim_unit
from pkpd.pkpd_dispatch import pk_word, pk_fptr, pk_iptr, pkpd_options, pkpd_affine_words

#: Units per task below which a split is not worth a task (cost reasoning: one unit is at least a few hundred
#: float32 operations; a task costs a pool wake-up).
comptime _MIN_UNITS_PER_TASK = 4


def _tasks(units: Int) -> Int:
    var cores = num_physical_cores()
    var t = (units + _MIN_UNITS_PER_TASK - 1) // _MIN_UNITS_PER_TASK
    var cap = 4 * cores if cores > 0 else 1
    if t > cap:
        t = cap
    return t if t > 1 else 1


def pkpd_expm_host(aa: Int, pp: Int) raises:
    var b = pk_word(pp, 0)
    var n = pk_word(pp, 1)
    var words = pk_expm_ws_words(n)
    var ws_list = List[Float32](length=b * words, fill=Float32(0))
    # lane w641: n pivot words per matrix (pkpd/units.mojo `pk_expm_unit`; was PK_MMAX, the 17 x 17 bound)
    var piv_list = List[Int32](length=b * n, fill=Int32(0))
    var a = pk_fptr(pk_word(aa, 0))
    var dst = pk_fptr(pk_word(aa, 1))
    var status = pk_iptr(pk_word(aa, 2))
    var ws = ws_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var piv = piv_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = _tasks(b)
    var chunk = (b + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for i in range(t * chunk, min((t + 1) * chunk, b)):
            pk_expm_unit(a, dst, status, ws, piv, n, words, i)

    host_parallelize(task, tasks, 32 * b * n * n * n)
    _ = ws_list^
    _ = piv_list^


def pkpd_expm_affine_host(aa: Int, pp: Int) raises:
    var b = pk_word(pp, 0)
    var n = pk_word(pp, 1)
    var m = pk_word(pp, 2)
    var units = b * m
    var words = pkpd_affine_words(n)
    var ws_list = List[Float32](length=units * words, fill=Float32(0))
    var piv_list = List[Int32](length=units * PK_MMAX, fill=Int32(0))
    var a = pk_fptr(pk_word(aa, 0))
    var x0 = pk_fptr(pk_word(aa, 1))
    var u = pk_fptr(pk_word(aa, 2))
    var times = pk_fptr(pk_word(aa, 3))
    var dst = pk_fptr(pk_word(aa, 4))
    var status = pk_iptr(pk_word(aa, 5))
    var ws = ws_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var piv = piv_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = _tasks(units)
    var chunk = (units + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for i in range(t * chunk, min((t + 1) * chunk, units)):
            pk_expm_affine_unit(a, x0, u, times, dst, status, ws, piv, n, m, words, i)

    host_parallelize(task, tasks, 64 * units * n * n * n)
    _ = ws_list^
    _ = piv_list^


def _sim_host[METHOD: Int](aa: Int, pp: Int, ff: Int) raises:
    var opt = pkpd_options(pp, ff)
    var n = opt.n
    var subjects = pk_word(pp, 3)
    var rows = pk_word(pp, 4)
    var nparams = pk_word(pp, 5)
    var words = pk_engine_words(METHOD, opt.route, n)
    var pivots = PK_MMAX
    comptime if METHOD == PK_METHOD_EXPM_TANGENT:
        words = pk_engine_words(PK_METHOD_EXPM, opt.route, n)  # lane w1116: the linear propagator's words
    comptime if (METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT
                 or METHOD == PK_METHOD_EXPM_TANGENT):
        pivots = PK_TANGENT_PIV  # a tangent unit's pivot words (pkpd/units.mojo `pk_sim_unit`)
    var ws_list = List[Float32](length=subjects * words, fill=Float32(0))
    var piv_list = List[Int32](length=subjects * pivots, fill=Int32(0))
    # the records, laid out from the caller's columns (pkpd/records.mojo)
    var rf_list = List[Float32](length=rows * PK_REC_F, fill=Float32(0))
    var ri_list = List[Int32](length=rows * PK_REC_I, fill=Int32(0))
    var rf = rf_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ri = ri_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    pk_pack_records(pk_word(aa, 0), pk_word(aa, 1), rf, ri, rows)
    var off = pk_iptr(pk_word(aa, 2))
    var prm = pk_fptr(pk_word(aa, 3))
    var dmod = pk_fptr(pk_word(aa, 4))
    var x0 = pk_fptr(pk_word(aa, 5))
    var spec = pk_iptr(pk_word(aa, 6))
    var out = pk_fptr(pk_word(aa, 7))
    var stat = pk_iptr(pk_word(aa, 8))
    var ws = ws_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var piv = piv_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = _tasks(subjects)
    var chunk = (subjects + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for s in range(t * chunk, min((t + 1) * chunk, subjects)):
            pk_sim_unit[METHOD](opt, rf, ri, off, prm, nparams, dmod, x0, spec, out, stat, ws, piv, words, rows, s)

    host_parallelize(task, tasks, rows * n * n * 512)
    _ = rf_list^
    _ = ri_list^
    _ = ws_list^
    _ = piv_list^


def pkpd_sim_host(aa: Int, pp: Int, ff: Int) raises:
    var method = pk_word(pp, 0)
    if method == PK_METHOD_ANALYTIC3:
        _sim_host[PK_METHOD_ANALYTIC3](aa, pp, ff)
    elif method == PK_METHOD_EXPM:
        _sim_host[PK_METHOD_EXPM](aa, pp, ff)
    elif method == PK_METHOD_RK45:
        _sim_host[PK_METHOD_RK45](aa, pp, ff)
    elif method == PK_METHOD_BDF:
        _sim_host[PK_METHOD_BDF](aa, pp, ff)
    # lane w1116: the tangent units of a caller who asked for sensitivities (once per call, after the four plain methods)
    elif method == PK_METHOD_RK45_TANGENT:
        _sim_host[PK_METHOD_RK45_TANGENT](aa, pp, ff)
    elif method == PK_METHOD_BDF_TANGENT:
        _sim_host[PK_METHOD_BDF_TANGENT](aa, pp, ff)
    else:
        _sim_host[PK_METHOD_EXPM_TANGENT](aa, pp, ff)
