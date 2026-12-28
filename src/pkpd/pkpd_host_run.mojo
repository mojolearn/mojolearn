# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the pharmacometrics numerics (lane pk-ode-1): every unit (matrix, (matrix, time) pair or
subject) is independent, so the units are split into contiguous ranges across the host cores (`host_parallelize`,
the caller's floating-point environment on every task) and each task runs the same unit bodies the device kernels
run (pkpd/kernels.mojo). The words do not depend on the split."""
from std.sys.info import num_physical_cores
from std.sys.compile import is_defined
from std.memory import bitcast
from core.host_parallel import host_parallelize
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import (
    PK_MMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_REC_F, PK_REC_I,
)
from pkpd.records import pk_pack_records
from pkpd.expm_bodies import pk_expm_ws_words
from pkpd.engine import PkOptions, pk_engine_words
from pkpd.units import pk_expm_unit, pk_expm_affine_unit, pk_sim_unit
from pkpd.pkpd_dispatch import pk_word, pk_fptr, pk_iptr, pkpd_options, pkpd_affine_words

#: Units per task below which a split is not worth a task (cost reasoning: one unit is at least a few hundred
#: float32 operations; a task costs a pool wake-up).
comptime _MIN_UNITS_PER_TASK = 4

#: The host sabotage build (-D MOJOLEARN_HOST_SABOTAGE=1, the CPU gate's negative control): every unit's first output word
#: has its lowest bit flipped. Compiled out of every other build.
comptime PKPD_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


@always_inline
def _sabotage(p: FPtr, at: Int):
    comptime if PKPD_HOST_SABOTAGE:
        p[unsafe_offset=at] = bitcast[DType.float32](bitcast[DType.uint32](p[unsafe_offset=at]) ^ UInt32(1))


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
            _sabotage(dst, i * n * n)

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
            _sabotage(dst, i * n)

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
    var ws_list = List[Float32](length=subjects * words, fill=Float32(0))
    var piv_list = List[Int32](length=subjects * PK_MMAX, fill=Int32(0))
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
            if Int(off[unsafe_offset=s + 1]) > Int(off[unsafe_offset=s]) and Int(off[unsafe_offset=s]) >= 0 and Int(off[unsafe_offset=s + 1]) <= rows:
                _sabotage(out, Int(off[unsafe_offset=s]) * n)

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
    else:
        _sim_host[PK_METHOD_BDF](aa, pp, ff)
