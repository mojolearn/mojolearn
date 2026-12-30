# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the drug-development family (lane nf-pharmadev, 2026-12-01): every unit (a subject) is
independent, so the units are split into contiguous ranges across the host cores (`host_parallelize`) and each task
runs the same unit bodies the device kernels run (pharmadev/kernels.mojo). The words do not depend on the split."""
from std.sys.info import num_physical_cores
from core.host_parallel import host_parallelize
from pkpd.pkpd_dispatch import pk_word, pk_real, pk_fptr, pk_iptr
from pharmadev.units import pd_nca_unit, pd_drc_unit, pd_pbpk_unit
from pharmadev.pbpk_bodies import pb_conc_tangent_unit  # lane w1121
from pharmadev.codes import PB_N, PB_PRM, PB_CONC
from pharmadev.pharmadev_dispatch import pd_pbpk_options
from pkpd.codes import (
    PK_MMAX, PK_ROUTE_IV, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_REC_F, PK_REC_I,
)
from pkpd.records import pk_pack_records
from pkpd.engine import pk_engine_words
from pharmadev.drc_bodies import pd_drc_ws_words
from pharmadev.be_bodies import pd_be_run
from core.d64_words import dw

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


def pd_nca_host(aa: Int, pp: Int, ff: Int) raises:
    var subjects = pk_word(pp, 0)
    var rows = pk_word(pp, 1)
    var auc_method = pk_word(pp, 2)
    var route = pk_word(pp, 3)
    var min_points = pk_word(pp, 4)
    var allow_tmax = pk_word(pp, 5) != 0
    var first_tmax = pk_word(pp, 6) != 0
    var adj_factor = Float32(pk_real(ff, 0))
    var ws_list = List[Float32](length=2 * rows, fill=Float32(0))
    var t = pk_fptr(pk_word(aa, 0))
    var c = pk_fptr(pk_word(aa, 1))
    var off = pk_iptr(pk_word(aa, 2))
    var dose = pk_fptr(pk_word(aa, 3))
    var dur = pk_fptr(pk_word(aa, 4))
    var dst = pk_fptr(pk_word(aa, 5))
    var ist = pk_iptr(pk_word(aa, 6))
    var ws = ws_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = _tasks(subjects)
    var chunk = (subjects + tasks - 1) // tasks

    def task(k: Int) {imm}:
        for s in range(k * chunk, min((k + 1) * chunk, subjects)):
            pd_nca_unit(auc_method, route, min_points, allow_tmax, first_tmax, adj_factor, t, c, off, dose, dur, ws,
                        dst, ist, rows, subjects, s)

    host_parallelize(task, tasks, 128 * rows + 256 * subjects)
    _ = ws_list^


def pd_drc_host(aa: Int, pp: Int, ff: Int) raises:
    var model = pk_word(pp, 0)
    var curves = pk_word(pp, 1)
    var rows = pk_word(pp, 2)
    var p = pk_word(pp, 3)
    var max_iter = pk_word(pp, 4)
    var has_w = pk_word(pp, 5) != 0
    var has_start = pk_word(pp, 6) != 0
    var rel_tol = Float32(pk_real(ff, 0))
    var ws_list = List[Float32](length=pd_drc_ws_words(rows, curves, p), fill=Float32(0))
    var dose = pk_fptr(pk_word(aa, 0))
    var resp = pk_fptr(pk_word(aa, 1))
    var wts = pk_fptr(pk_word(aa, 2))   # no pointer select (reads zeros on Metal); never read without weights
    var off = pk_iptr(pk_word(aa, 3))
    var start = pk_fptr(pk_word(aa, 4))   # no pointer select (reads zeros on Metal); never read without a start
    var params = pk_fptr(pk_word(aa, 5))
    var se = pk_fptr(pk_word(aa, 6))
    var stats = pk_fptr(pk_word(aa, 7))
    var ist = pk_iptr(pk_word(aa, 8))
    var ws = ws_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = _tasks(curves)
    var chunk = (curves + tasks - 1) // tasks

    def task(k: Int) {imm}:
        for cv in range(k * chunk, min((k + 1) * chunk, curves)):
            pd_drc_unit(model, p, dose, resp, wts, has_w, start, has_start, off, max_iter, rel_tol, ws, params, se,
                        stats, ist, cv)

    # an iteration of a curve's fit: a row's response and its p derivatives (a power or an exponential each), the p x p
    # products; ten iterations taken as the usual end
    host_parallelize(task, tasks, min(max(max_iter, 1), 10) * rows * (64 * (p + 1) + 2 * p * p))
    _ = ws_list^


def _pbpk_host[METHOD: Int](aa: Int, pp: Int, ff: Int) raises:
    var opt = pd_pbpk_options(pp, ff)
    var subjects = pk_word(pp, 1)
    var rows = pk_word(pp, 2)
    var mm = pk_word(pp, 3) != 0
    var words = PB_PRM + pk_engine_words(METHOD, PK_ROUTE_IV, PB_N)
    var ws_list = List[Float32](length=subjects * words, fill=Float32(0))
    var piv_list = List[Int32](length=subjects * PK_MMAX, fill=Int32(0))
    # the records, laid out from the caller's columns (pkpd/records.mojo)
    var rf_list = List[Float32](length=rows * PK_REC_F, fill=Float32(0))
    var ri_list = List[Int32](length=rows * PK_REC_I, fill=Int32(0))
    var rf = rf_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ri = ri_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    pk_pack_records(pk_word(aa, 0), pk_word(aa, 1), rf, ri, rows)
    var off = pk_iptr(pk_word(aa, 2))
    var phys = pk_fptr(pk_word(aa, 3))
    var dmod = pk_fptr(pk_word(aa, 4))
    var x0 = pk_fptr(pk_word(aa, 5))
    var spec = pk_iptr(pk_word(aa, 6))
    var dst = pk_fptr(pk_word(aa, 7))
    var conc = pk_fptr(pk_word(aa, 8))
    var stat = pk_iptr(pk_word(aa, 9))
    var ws = ws_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var piv = piv_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = _tasks(subjects)
    var chunk = (subjects + tasks - 1) // tasks

    def task(k: Int) {imm}:
        for s in range(k * chunk, min((k + 1) * chunk, subjects)):
            pd_pbpk_unit[METHOD](opt, phys, mm, spec, rf, ri, off, dmod, x0, dst, conc, stat, ws, piv, words, rows, s)

    host_parallelize(task, tasks, 131072 * rows)
    _ = rf_list^
    _ = ri_list^
    _ = ws_list^
    _ = piv_list^


def pd_pbpk_host(aa: Int, pp: Int, ff: Int) raises:
    var method = pk_word(pp, 0)
    if method == PK_METHOD_EXPM:
        _pbpk_host[PK_METHOD_EXPM](aa, pp, ff)
    elif method == PK_METHOD_RK45:
        _pbpk_host[PK_METHOD_RK45](aa, pp, ff)
    else:
        _pbpk_host[PK_METHOD_BDF](aa, pp, ff)


def pd_conc_host(aa: Int, pp: Int, ff: Int) raises:
    """pbpk_simulate's `concentration_sensitivities` on the host column (lane w1121): the units (subject, direction)
    split into contiguous ranges across the cores, each calling the body the device kernel runs
    (pharmadev/pbpk_bodies.mojo `pb_conc_tangent_unit`). The words do not depend on the split: every unit writes its
    own rows and columns."""
    var subjects = pk_word(pp, 0)
    var dirs = pk_word(pp, 2)
    var first_word = pk_word(pp, 3)
    var sens = pk_fptr(pk_word(aa, 0))
    var amounts = pk_fptr(pk_word(aa, 1))
    var phys = pk_fptr(pk_word(aa, 2))
    var off = pk_iptr(pk_word(aa, 3))
    var dst = pk_fptr(pk_word(aa, 4))
    var units = subjects * dirs
    var tasks = _tasks(units)
    var chunk = (units + tasks - 1) // tasks

    def task(k: Int) {imm}:
        for u in range(k * chunk, min((k + 1) * chunk, units)):
            pb_conc_tangent_unit(sens, amounts, phys, off, dirs, first_word, u % subjects, u // subjects, dst)

    # a unit's cost: its rows, each PB_CONC columns of a few float32 operations
    host_parallelize(task, tasks, 64 * PB_CONC * pk_word(pp, 1) * dirs)


def pd_be_host(aa: Int, pp: Int, ff: Int) raises:
    """Bioequivalence on the host column (lane cov-nf-c-gpu-bayesbe, 2026-12-01): pharmadev/be_bodies.mojo
    `pd_be_run`, one host task per metric, the body the device kernel runs."""
    pd_be_run(pk_word(pp, 0), pk_word(aa, 0), pk_word(pp, 1), pk_word(aa, 1), pk_word(pp, 2), pk_word(aa, 2),
              pk_word(pp, 3), dw(pk_real(ff, 0)), dw(pk_real(ff, 1)), dw(pk_real(ff, 2)), pk_word(aa, 3),
              pk_word(aa, 4))
