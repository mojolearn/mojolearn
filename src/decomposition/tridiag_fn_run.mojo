# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF linalg.eigh_tridiagonal AND eigvalsh_tridiagonal (lane w530-t8, 2026-12-20) on the host column and on
this library's GPU: a batch of B symmetric tridiagonal problems of order n (the entry gathered them, broadcast, into
contiguous B x n diagonals and B x n off-diagonals, the last off-diagonal word of each problem 0), the selected
eigenvalues (and vectors) of each. Every unit is one function of this file over the body's items, called by the
host's closures and by the kernels alike, so the host column and every GPU column make the same words.

ONE BODY PER PRECISION (core/tridiag64.mojo's module note):
  float32  x_decomp/eigh_tridiag_cells.mojo, the bisection, gap test and twisted vectors of the decompositions'
           symmetric eigensolvers (the dense eigh's tridiagonal route and the Lanczos T solve,
           x_decomp/eigh_ops.mojo `eigh_op_tridiag` / x_decomp/eigh_ops_host.mojo `eigh_op_tridiag_host`), with its
           refusal: when two selected eigenvalues are too close for twisted vectors (`td_gap_item`), that problem is
           solved again by `eigh_op_tridiag` itself (its dense Jacobi fallback) and its selected columns taken.
  float64  core/tridiag64.mojo, the DPSS tapers' bisection and inverse iteration (clusters orthogonalised, so no
           fallback is needed).

THE STAGES (the units, in order; each writes only its own words):
  flush     float32 only: the input's subnormals flushed (`eo_flush_item`, the float32 route's denormal policy)
  plan      one unit per problem: the power of two that brings max(|d|, |e|) into [1, 2) (its exponent k) and
            whether T is zero (`td_tmax` / `t64_tmax`); scale: d, e times 2^k, exactly (the items' own range scale,
            taken before them, so every finite T is in their range)
  count     select='v' only, one unit per problem: the eigenvalues at or below vl and vu (the Sturm count), so the
            problem's selection is [N(vl), N(vu)) (SciPy's (vl, vu]); the host reads the counts back once to size the
            outputs (every problem must select as many: SciPy stacks the batch's results)
  values    one unit per selected index (plus, with vectors, the gap test's neighbours and the ends): the bisection
  vectors   float32: `td_gap_item` then `td_vec_item` per selected index into column j of the (n, M) block; float64:
            `t64_cluster_unit` per selected index (a cluster's first index computes its members)
  sign      one unit per column: the largest-magnitude entry made positive (a zero T: the unit vectors e_k)
  out       one unit per value: the eigenvalue times 2^-k (0 for a zero T)
A zero T has the eigenvalues 0 and the unit vectors as its eigenvectors; the plan marks it and the units write that
answer. The values are ascending by construction (the bisection by the count is monotone in the index).

CARE: nothing here runs for a caller that did not ask for it: the vectors' stages and their scratch only with
eigvals_only False, the count only for select='v', the fallback only for a refused problem. Host loops on the GPU
path: the stages' launches, the read-back of the counts ('v') and of the refusal words (vectors, float32), and the
fallback's one solve per refused problem (`# driver-loop: over the refused problems`). No state: a second binary
compiling this file holds nothing.
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.cast_in import f32_to_f64_bits
from core.device_lent import (
    LENT_INFINITE, LENT_NAN, LentAnswers, device_view, lent_marks, lent_words, publish_words,
)
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT
from core.host_parallel import host_parallelize
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.fn_entry_kit import FnArray, FnResult, FN_F32, FN_F64
from core.d64_words import D64, D64_ZERO, D64_ONE, dmul
from core.tridiag64 import (
    T64W, T64_WS_PER_POINT, T64_ORTOL, t64_emax, t64_pivmin, t64_sturm, t64_eig_unit, t64_cluster_unit,
    t64_sign_col, t64_onenorm, t64_tmax, t64_exponent, t64_ldexp,
)
from x_decomp.cells import F32Ptr, I32Ptr, eo_flush_item
from x_decomp.eigh_tridiag_cells import (
    td_bisect_item, td_gap_item, td_vec_item, tf_ldexp, td_tmax, td_pow2_exponent, td_count_item,
    td_sel_bisect_index, td_value, td_sign_col_item,
)
from x_decomp.eigh_ops_host import eigh_op_tridiag_host
from x_decomp.eigh_ops import eigh_op_tridiag, eigh_op_tridiag_words

#: select's codes (SciPy's _conv_dict)
comptime TD_SELECT_ALL = 0
comptime TD_SELECT_VALUE = 1
comptime TD_SELECT_INDEX = 2

#: the plan words of a problem: 0 the scale exponent k, 1 T is zero, 2 the first selected index, 3 the selected count
comptime TD_PLAN = 4
#: the float32 items' info words of a problem (x_decomp/eigh_tridiag_cells.mojo: 0 the scale, 2 refused)
comptime TD_INFO = 4

#: Threads per block of every launch here (one thread per unit, no shared memory: a hardware choice).
comptime TD_TPB = 64

#: This module's ONE process-lifetime DeviceContext (core/neural_context.mojo).
comptime TD_CTX_SLOT = STRUCTURED_CTX_SLOT

comptime _NOT_CONVERGED = "LinAlgError: mojolearn.linalg.eigh_tridiagonal: the eigenvalue computation did not converge"


struct TdRun(Movable):
    """One call: the gathered problems and the selection (the entry fills it)."""
    var nb: Int  # problems
    var n: Int  # order of each
    var vectors: Bool
    var sel: Int  # TD_SELECT_*
    var il: Int  # select='a' / 'i': the first index
    var count: Int  # select='a' / 'i': the selected count
    var vlh: Float32  # select='v', float32: the bounds as float32 pairs (hi, lo)
    var vll: Float32
    var vuh: Float32
    var vul: Float32
    var vl64: UInt64  # select='v', float64: the bounds' words
    var vu64: UInt64
    var d32: List[Float32]  # float32 problems (B x n), as given (the fallback reads them)
    var e32: List[Float32]
    var d64: List[UInt64]  # float64 problems (B x n words)
    var e64: List[UInt64]
    var batch: List[Int]  # the broadcast batch extents (empty: one problem)
    #: the problems when d or e lies on the device (`td_problems_there`): d's words, then e's, in the call's width, in the
    #: place of the four lists; the answers then stay there. Both empty: a call given host arrays
    var there32: List[DeviceBuffer[DType.float32]]
    var there64: List[DeviceBuffer[DType.uint64]]
    #: a GPU's float32 run asked to leave the vectors on the device for the caller's next step: they are kept[0], no field
    var stays: Bool
    var kept: List[DeviceBuffer[DType.float32]]

    def __init__(out self):
        self.stays = False
        self.kept = List[DeviceBuffer[DType.float32]]()
        self.there32 = List[DeviceBuffer[DType.float32]]()
        self.there64 = List[DeviceBuffer[DType.uint64]]()
        self.nb = 0
        self.n = 0
        self.vectors = False
        self.sel = TD_SELECT_ALL
        self.il = 0
        self.count = 0
        self.vlh = Float32(0.0)
        self.vll = Float32(0.0)
        self.vuh = Float32(0.0)
        self.vul = Float32(0.0)
        self.vl64 = UInt64(0)
        self.vu64 = UInt64(0)
        self.d32 = List[Float32]()
        self.e32 = List[Float32]()
        self.d64 = List[UInt64]()
        self.e64 = List[UInt64]()
        self.batch = List[Int]()


@always_inline
def _fp(l: List[Float32]) -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(l.unsafe_ptr()))


@always_inline
def _ip(l: List[Int32]) -> I32Ptr:
    return I32Ptr(unsafe_from_address=Int(l.unsafe_ptr()))


@always_inline
def _wp(l: List[UInt64]) -> T64W:
    return T64W(unsafe_from_address=Int(l.unsafe_ptr()))


def _shapes(run: TdRun, m: Int) -> Tuple[List[Int], List[Int]]:
    """The outputs' shapes: w the batch's extents then (M,); v the batch's extents then (n, M)."""
    var ws = run.batch.copy()
    ws.append(m)
    var vs = run.batch.copy()
    vs.append(run.n)
    vs.append(m)
    return (ws^, vs^)


def _settle(run: TdRun, plan: I32Ptr) raises -> Int:
    """The selected count M of every problem (the plan's word 3, the same for all: SciPy stacks the batch's
    results, so differing counts are refused in numpy's words)."""
    if run.nb == 0:
        return run.count
    var m = Int(plan[unsafe_offset=3])
    for b in range(1, run.nb):  # small-loop(the batch's problems: one word each, once per call)
        if Int(plan[unsafe_offset=b * TD_PLAN + 3]) != m:
            raise Error("ValueError: all input arrays must have the same shape")
    return m


def _plan_words(run: TdRun) -> List[Int32]:
    """The plan before the stages: select='a' / 'i' the host's first index and count, 'v' zeros (its count stage
    writes them)."""
    var plan = List[Int32](length=max(run.nb * TD_PLAN, 1), fill=Int32(0))
    if run.sel != TD_SELECT_VALUE:
        for b in range(run.nb):  # small-loop(the batch's problems: two words each, once per call)
            plan[b * TD_PLAN + 2] = Int32(run.il)
            plan[b * TD_PLAN + 3] = Int32(run.count)
    return plan^


# ---------------------------------------------------------------- the units (one body for the host and the kernels)


@always_inline
def _f_flush_unit(t: Int, n: Int, d: F32Ptr, e: F32Ptr, dd: F32Ptr, ee: F32Ptr):
    var b = t // n
    eo_flush_item(d.unsafe_offset(b * n), e.unsafe_offset(b * n), dd.unsafe_offset(b * n), ee.unsafe_offset(b * n), t - b * n, n)


@always_inline
def _f_plan_unit(b: Int, n: Int, dd: F32Ptr, ee: F32Ptr, plan: I32Ptr):
    var m = td_tmax(dd.unsafe_offset(b * n), ee.unsafe_offset(b * n), n)
    plan[unsafe_offset=b * TD_PLAN] = Int32(td_pow2_exponent(m))
    plan[unsafe_offset=b * TD_PLAN + 1] = Int32(1) if m == Float32(0.0) else Int32(0)


@always_inline
def _f_scale_unit(t: Int, n: Int, dd: F32Ptr, ee: F32Ptr, plan: I32Ptr):
    var k = Int(plan[unsafe_offset=(t // n) * TD_PLAN])
    dd[unsafe_offset=t] = tf_ldexp(dd[unsafe_offset=t], k)
    ee[unsafe_offset=t] = tf_ldexp(ee[unsafe_offset=t], k)


@always_inline
def _f_count_unit(b: Int, n: Int, dd: F32Ptr, ee: F32Ptr, plan: I32Ptr, vlh: Float32, vll: Float32, vuh: Float32,
                  vul: Float32):
    var k = Int(plan[unsafe_offset=b * TD_PLAN])
    var lo = td_count_item(dd.unsafe_offset(b * n), ee.unsafe_offset(b * n), n, vlh, vll, k)
    var hi = td_count_item(dd.unsafe_offset(b * n), ee.unsafe_offset(b * n), n, vuh, vul, k)
    plan[unsafe_offset=b * TD_PLAN + 2] = Int32(lo)
    plan[unsafe_offset=b * TD_PLAN + 3] = Int32(max(hi - lo, 0))  # (audit w530-t8a: a rounded count is never negative)


@always_inline
def _f_bisect_unit[VEC: Bool](t: Int, n: Int, m: Int, units: Int, dd: F32Ptr, ee: F32Ptr, info: F32Ptr, wh: F32Ptr,
                              wl: F32Ptr, plan: I32Ptr):
    var b = t // units
    if plan[unsafe_offset=b * TD_PLAN + 1] != 0:
        return
    var k = td_sel_bisect_index(t - b * units, Int(plan[unsafe_offset=b * TD_PLAN + 2]), m, n, VEC)
    if k < 0:
        return
    td_bisect_item(dd.unsafe_offset(b * n), ee.unsafe_offset(b * n), info.unsafe_offset(b * TD_INFO), wh.unsafe_offset(b * n), wl.unsafe_offset(b * n), n, k)


@always_inline
def _f_value_unit[VEC: Bool](t: Int, n: Int, m: Int, wh: F32Ptr, wl: F32Ptr, info: F32Ptr, wf: F32Ptr, plan: I32Ptr):
    var b = t // m
    if plan[unsafe_offset=b * TD_PLAN + 1] != 0:
        return
    var k = Int(plan[unsafe_offset=b * TD_PLAN + 2]) + t - b * m
    comptime if VEC:
        td_gap_item(wh.unsafe_offset(b * n), wl.unsafe_offset(b * n), info.unsafe_offset(b * TD_INFO), wf.unsafe_offset(b * n), n, k)
    else:
        wf[unsafe_offset=b * n + k] = td_value(wh.unsafe_offset(b * n), wl.unsafe_offset(b * n), info.unsafe_offset(b * TD_INFO), k)


@always_inline
def _f_vec_unit(t: Int, n: Int, m: Int, dd: F32Ptr, ee: F32Ptr, info: F32Ptr, wh: F32Ptr, wl: F32Ptr, dph: F32Ptr,
                dpl: F32Ptr, dmh: F32Ptr, dml: F32Ptr, z: F32Ptr, plan: I32Ptr):
    var b = t // m
    if plan[unsafe_offset=b * TD_PLAN + 1] != 0:
        return
    var j = t - b * m
    var base = b * n * m
    td_vec_item(dd.unsafe_offset(b * n), ee.unsafe_offset(b * n), info.unsafe_offset(b * TD_INFO), wh.unsafe_offset(b * n), wl.unsafe_offset(b * n), dph.unsafe_offset(base), dpl.unsafe_offset(base),
                dmh.unsafe_offset(base), dml.unsafe_offset(base), z.unsafe_offset(base), n, Int(plan[unsafe_offset=b * TD_PLAN + 2]) + j, j, m)


@always_inline
def _f_sign_unit(t: Int, n: Int, m: Int, z: F32Ptr, info: F32Ptr, plan: I32Ptr):
    var b = t // m
    var j = t - b * m
    var base = b * n * m
    if plan[unsafe_offset=b * TD_PLAN + 1] != 0:
        var k = Int(plan[unsafe_offset=b * TD_PLAN + 2]) + j
        for i in range(n):  # the unit vector e_k (a zero T)
            z[unsafe_offset=base + i * m + j] = Float32(1.0) if i == k else Float32(0.0)
    elif info[unsafe_offset=b * TD_INFO + 2] == Float32(0.0):
        td_sign_col_item(z.unsafe_offset(base), n, m, j)


@always_inline
def _f_wout_unit(t: Int, n: Int, m: Int, wf: F32Ptr, w: F32Ptr, plan: I32Ptr):
    var b = t // m
    if plan[unsafe_offset=b * TD_PLAN + 1] != 0:
        w[unsafe_offset=t] = Float32(0.0)
    else:
        var k = Int(plan[unsafe_offset=b * TD_PLAN + 2]) + t - b * m
        w[unsafe_offset=t] = tf_ldexp(wf[unsafe_offset=b * n + k], -Int(plan[unsafe_offset=b * TD_PLAN]))


@always_inline
def _d_plan_unit(b: Int, n: Int, d: T64W, e: T64W, plan: I32Ptr, ortol: T64W):
    var m = t64_tmax(d.unsafe_offset(b * n), e.unsafe_offset(b * n), n)
    var k = t64_exponent(m)
    plan[unsafe_offset=b * TD_PLAN] = Int32(k)
    plan[unsafe_offset=b * TD_PLAN + 1] = Int32(1) if m == D64_ZERO else Int32(0)
    # the cluster width of the scaled T (core/tridiag64.mojo: dstein's 1e-3 ||T||_1); the scale is exact, so the
    # norm of the scaled T is the scaled norm
    ortol[unsafe_offset=b] = t64_ldexp(dmul(T64_ORTOL, t64_onenorm(d.unsafe_offset(b * n), e.unsafe_offset(b * n), n)), k)


@always_inline
def _d_scale_unit(t: Int, n: Int, d: T64W, e: T64W, plan: I32Ptr):
    var k = Int(plan[unsafe_offset=(t // n) * TD_PLAN])
    d[unsafe_offset=t] = t64_ldexp(d[unsafe_offset=t], k)
    e[unsafe_offset=t] = t64_ldexp(e[unsafe_offset=t], k)


@always_inline
def _d_count_unit(b: Int, n: Int, d: T64W, e: T64W, plan: I32Ptr, vl: UInt64, vu: UInt64):
    var k = Int(plan[unsafe_offset=b * TD_PLAN])
    var pv = t64_pivmin(t64_emax(e.unsafe_offset(b * n), n))
    var lo = t64_sturm(d.unsafe_offset(b * n), e.unsafe_offset(b * n), n, t64_ldexp(vl, k), pv)
    var hi = t64_sturm(d.unsafe_offset(b * n), e.unsafe_offset(b * n), n, t64_ldexp(vu, k), pv)
    plan[unsafe_offset=b * TD_PLAN + 2] = Int32(lo)
    plan[unsafe_offset=b * TD_PLAN + 3] = Int32(max(hi - lo, 0))  # (audit w530-t8a: a rounded count is never negative)


@always_inline
def _d_eig_unit(t: Int, n: Int, m: Int, d: T64W, e: T64W, plan: I32Ptr, lam: T64W):
    var b = t // m
    if plan[unsafe_offset=b * TD_PLAN + 1] != 0:
        lam[unsafe_offset=t] = D64_ZERO
        return
    lam[unsafe_offset=t] = t64_eig_unit(d.unsafe_offset(b * n), e.unsafe_offset(b * n), n, Int(plan[unsafe_offset=b * TD_PLAN + 2]) + t - b * m)


@always_inline
def _d_vec_unit(t: Int, n: Int, m: Int, d: T64W, e: T64W, plan: I32Ptr, lam: T64W, ortol: T64W, ws: T64W, z: T64W):
    var b = t // m
    if plan[unsafe_offset=b * TD_PLAN + 1] != 0:
        return
    t64_cluster_unit(d.unsafe_offset(b * n), e.unsafe_offset(b * n), n, lam.unsafe_offset(b * m), t - b * m, m, ortol[unsafe_offset=b], ws.unsafe_offset(t * T64_WS_PER_POINT * n),
                     z.unsafe_offset(b * n * m), m)


@always_inline
def _d_sign_unit(t: Int, n: Int, m: Int, z: T64W, plan: I32Ptr):
    var b = t // m
    var j = t - b * m
    var base = b * n * m
    if plan[unsafe_offset=b * TD_PLAN + 1] != 0:
        var k = Int(plan[unsafe_offset=b * TD_PLAN + 2]) + j
        for i in range(n):  # the unit vector e_k (a zero T)
            z[unsafe_offset=base + i * m + j] = D64_ONE if i == k else D64_ZERO
    else:
        t64_sign_col(z.unsafe_offset(base).unsafe_offset(j), n, m)


@always_inline
def _d_wout_unit(t: Int, n: Int, m: Int, lam: T64W, w: T64W, plan: I32Ptr):
    var b = t // m
    if plan[unsafe_offset=b * TD_PLAN + 1] != 0:
        w[unsafe_offset=t] = D64_ZERO
    else:
        w[unsafe_offset=t] = t64_ldexp(lam[unsafe_offset=t], -Int(plan[unsafe_offset=b * TD_PLAN]))


@always_inline
def _gather_unit(t: Int, n: Int, m: Int, b: Int, il: Int, wsrc: F32Ptr, zsrc: F32Ptr, w: F32Ptr, z: F32Ptr):
    """The fallback's copy (one refused problem b): unit t < m a value, then the selected columns' (n, m) words
    from the full n x n answer of `eigh_op_tridiag`."""
    if t < m:
        w[unsafe_offset=b * m + t] = wsrc[unsafe_offset=il + t]
        return
    var q = t - m
    var i = q // m
    var j = q - i * m
    z[unsafe_offset=b * n * m + i * m + j] = zsrc[unsafe_offset=i * n + il + j]


# ---------------------------------------------------------------- the host column


def tdf_run_host(mut run: TdRun, mut fields: FnResult) raises:
    """Float32 problems on the host's cores (module note); the fields w (0) and, with vectors, v (1) allocated here
    once the selected count is known."""
    var nb = run.nb
    var n = run.n
    var total = nb * n
    var d0 = _fp(run.d32)
    var e0 = _fp(run.e32)
    var ddl = List[Float32](length=max(total, 1), fill=Float32(0.0))
    var eel = List[Float32](length=max(total, 1), fill=Float32(0.0))
    var dd = _fp(ddl)
    var ee = _fp(eel)
    var planl = _plan_words(run)
    var plan = _ip(planl)

    def flush(t: Int) {imm n, imm d0, imm e0, imm dd, imm ee}:
        _f_flush_unit(t, n, d0, e0, dd, ee)

    host_parallelize(flush, total, total)

    def plan_task(b: Int) {imm n, imm dd, imm ee, imm plan}:
        _f_plan_unit(b, n, dd, ee, plan)

    host_parallelize(plan_task, nb, total)

    def scale(t: Int) {imm n, imm dd, imm ee, imm plan}:
        _f_scale_unit(t, n, dd, ee, plan)

    host_parallelize(scale, total, total)
    if run.sel == TD_SELECT_VALUE:
        var vlh = run.vlh
        var vll = run.vll
        var vuh = run.vuh
        var vul = run.vul

        def count(b: Int) {imm n, imm dd, imm ee, imm plan, imm vlh, imm vll, imm vuh, imm vul}:
            _f_count_unit(b, n, dd, ee, plan, vlh, vll, vuh, vul)

        host_parallelize(count, nb, 64 * total)
    var m = _settle(run, plan)
    var shapes = _shapes(run, m)
    var w = F32Ptr(unsafe_from_address=fields.alloc(0, shapes[0]))
    var z_at = fields.alloc(1, shapes[1]) if run.vectors else 0
    var z = F32Ptr(unsafe_from_address=z_at)
    if m == 0 or nb == 0:
        _ = len(ddl)
        _ = len(eel)
        _ = len(planl)
        return
    var infol = List[Float32](length=nb * TD_INFO, fill=Float32(0.0))
    for b in range(nb):  # small-loop(the batch's problems: the scale word of each, once per call)
        infol[b * TD_INFO] = Float32(1.0)
    var whl = List[Float32](length=total, fill=Float32(0.0))
    var wll = List[Float32](length=total, fill=Float32(0.0))
    var wfl = List[Float32](length=total, fill=Float32(0.0))
    var info = _fp(infol)
    var wh = _fp(whl)
    var wl = _fp(wll)
    var wf = _fp(wfl)
    var vectors = run.vectors
    var units = m + 4 if vectors else m

    def bis(t: Int) {imm n, imm m, imm units, imm dd, imm ee, imm info, imm wh, imm wl, imm plan, imm vectors}:
        if vectors:
            _f_bisect_unit[True](t, n, m, units, dd, ee, info, wh, wl, plan)
        else:
            _f_bisect_unit[False](t, n, m, units, dd, ee, info, wh, wl, plan)

    host_parallelize(bis, nb * units, 64 * 40 * n * nb * units)

    def value_task(t: Int) {imm n, imm m, imm wh, imm wl, imm info, imm wf, imm plan, imm vectors}:
        if vectors:
            _f_value_unit[True](t, n, m, wh, wl, info, wf, plan)
        else:
            _f_value_unit[False](t, n, m, wh, wl, info, wf, plan)

    host_parallelize(value_task, nb * m, 16 * nb * m)
    if vectors:
        var cells = nb * n * m
        var dphl = List[Float32](length=cells, fill=Float32(0.0))
        var dpll = List[Float32](length=cells, fill=Float32(0.0))
        var dmhl = List[Float32](length=cells, fill=Float32(0.0))
        var dmll = List[Float32](length=cells, fill=Float32(0.0))
        var dph = _fp(dphl)
        var dpl = _fp(dpll)
        var dmh = _fp(dmhl)
        var dml = _fp(dmll)

        def vec(t: Int) {imm n, imm m, imm dd, imm ee, imm info, imm wh, imm wl, imm dph, imm dpl, imm dmh, imm dml,
                         imm z, imm plan}:
            _f_vec_unit(t, n, m, dd, ee, info, wh, wl, dph, dpl, dmh, dml, z, plan)

        host_parallelize(vec, nb * m, 120 * n * nb * m)

        def sgn(t: Int) {imm n, imm m, imm z, imm info, imm plan}:
            _f_sign_unit(t, n, m, z, info, plan)

        host_parallelize(sgn, nb * m, 3 * n * nb * m)
        _ = len(dphl)
        _ = len(dpll)
        _ = len(dmhl)
        _ = len(dmll)

    def wout(t: Int) {imm n, imm m, imm wf, imm w, imm plan}:
        _f_wout_unit(t, n, m, wf, w, plan)

    host_parallelize(wout, nb * m, nb * m)
    if vectors:
        # the refused problems (two selected eigenvalues too close for twisted vectors): `eigh_op_tridiag_host`, the
        # route's own fallback, on the problem as given; its selected values and columns replace the stages' words
        var wfull = List[Float32](length=n, fill=Float32(0.0))
        var zfull = List[Float32](length=n * n, fill=Float32(0.0))
        var wsrc = _fp(wfull)
        var zsrc = _fp(zfull)
        # the problem the gather copies: [b, its first selected index], set before each copy
        var which = List[Int32](length=2, fill=Int32(0))
        var wp = _ip(which)

        def gather(t: Int) {imm n, imm m, imm wp, imm wsrc, imm zsrc, imm w, imm z}:
            _gather_unit(t, n, m, Int(wp[unsafe_offset=0]), Int(wp[unsafe_offset=1]), wsrc, zsrc, w, z)

        for b in range(nb):  # driver-loop: over the refused problems (one fallback solve each)
            if plan[unsafe_offset=b * TD_PLAN + 1] != 0 or info[unsafe_offset=b * TD_INFO + 2] == Float32(0.0):
                continue
            if eigh_op_tridiag_host(d0.unsafe_offset(b * n), e0.unsafe_offset(b * n), wsrc, zsrc, n) != 0:
                raise Error(_NOT_CONVERGED)
            wp[unsafe_offset=0] = Int32(b)
            wp[unsafe_offset=1] = plan[unsafe_offset=b * TD_PLAN + 2]
            host_parallelize(gather, m * (n + 1), m * (n + 1))
        _ = len(wfull)
        _ = len(zfull)
        _ = len(which)
    _ = len(ddl)  # every list is read through its pointer by the tasks above
    _ = len(eel)
    _ = len(planl)
    _ = len(infol)
    _ = len(whl)
    _ = len(wll)
    _ = len(wfl)


def tdd_run_host(mut run: TdRun, mut fields: FnResult) raises:
    """Float64 problems on the host's cores (module note; core/tridiag64.mojo)."""
    var nb = run.nb
    var n = run.n
    var total = nb * n
    var d = _wp(run.d64)
    var e = _wp(run.e64)
    var planl = _plan_words(run)
    var plan = _ip(planl)
    var ortoll = List[UInt64](length=max(nb, 1), fill=UInt64(0))
    var ortol = _wp(ortoll)

    def plan_task(b: Int) {imm n, imm d, imm e, imm plan, imm ortol}:
        _d_plan_unit(b, n, d, e, plan, ortol)

    host_parallelize(plan_task, nb, 3 * total)

    def scale(t: Int) {imm n, imm d, imm e, imm plan}:
        _d_scale_unit(t, n, d, e, plan)

    host_parallelize(scale, total, 2 * total)
    if run.sel == TD_SELECT_VALUE:
        var vl = run.vl64
        var vu = run.vu64

        def count(b: Int) {imm n, imm d, imm e, imm plan, imm vl, imm vu}:
            _d_count_unit(b, n, d, e, plan, vl, vu)

        host_parallelize(count, nb, 16 * total)
    var m = _settle(run, plan)
    var shapes = _shapes(run, m)
    var w = T64W(unsafe_from_address=fields.alloc(0, shapes[0]))
    var z_at = fields.alloc(1, shapes[1]) if run.vectors else 0
    var z = T64W(unsafe_from_address=z_at)
    if m == 0 or nb == 0:
        _ = len(planl)
        _ = len(ortoll)
        return
    var laml = List[UInt64](length=nb * m, fill=UInt64(0))
    var lam = _wp(laml)

    def eig(t: Int) {imm n, imm m, imm d, imm e, imm plan, imm lam}:
        _d_eig_unit(t, n, m, d, e, plan, lam)

    host_parallelize(eig, nb * m, 64 * 8 * n * nb * m)
    if run.vectors:
        var wsl = List[UInt64](length=nb * m * T64_WS_PER_POINT * n, fill=UInt64(0))
        var ws = _wp(wsl)

        def vec(t: Int) {imm n, imm m, imm d, imm e, imm plan, imm lam, imm ortol, imm ws, imm z}:
            _d_vec_unit(t, n, m, d, e, plan, lam, ortol, ws, z)

        host_parallelize(vec, nb * m, 60 * n * nb * m)

        def sgn(t: Int) {imm n, imm m, imm z, imm plan}:
            _d_sign_unit(t, n, m, z, plan)

        host_parallelize(sgn, nb * m, 3 * n * nb * m)
        _ = len(wsl)

    def wout(t: Int) {imm n, imm m, imm lam, imm w, imm plan}:
        _d_wout_unit(t, n, m, lam, w, plan)

    host_parallelize(wout, nb * m, nb * m)
    _ = len(planl)  # every list is read through its pointer by the tasks above
    _ = len(ortoll)
    _ = len(laml)


# ---------------------------------------------------------------- the device column


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(count: Int) -> Int:
    return max(ceildiv(count, TD_TPB), 1)


def tdf_flush_kernel(d: F32Ptr, e: F32Ptr, dd: F32Ptr, ee: F32Ptr, n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _f_flush_unit(t, Int(n), d, e, dd, ee)


def tdf_plan_kernel(dd: F32Ptr, ee: F32Ptr, plan: I32Ptr, n: Int64, nb: Int64):
    var b = _gid()
    if b < Int(nb):
        _f_plan_unit(b, Int(n), dd, ee, plan)


def tdf_scale_kernel(dd: F32Ptr, ee: F32Ptr, plan: I32Ptr, n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _f_scale_unit(t, Int(n), dd, ee, plan)


def tdf_count_kernel(dd: F32Ptr, ee: F32Ptr, plan: I32Ptr, n: Int64, nb: Int64, vlh: Float32, vll: Float32,
                     vuh: Float32, vul: Float32):
    var b = _gid()
    if b < Int(nb):
        _f_count_unit(b, Int(n), dd, ee, plan, vlh, vll, vuh, vul)


def tdf_bisect_kernel[VEC: Bool](dd: F32Ptr, ee: F32Ptr, info: F32Ptr, wh: F32Ptr, wl: F32Ptr, plan: I32Ptr, n: Int64,
                                 m: Int64, units: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _f_bisect_unit[VEC](t, Int(n), Int(m), Int(units), dd, ee, info, wh, wl, plan)


def tdf_value_kernel[VEC: Bool](wh: F32Ptr, wl: F32Ptr, info: F32Ptr, wf: F32Ptr, plan: I32Ptr, n: Int64, m: Int64,
                                total: Int64):
    var t = _gid()
    if t < Int(total):
        _f_value_unit[VEC](t, Int(n), Int(m), wh, wl, info, wf, plan)


def tdf_vec_kernel(dd: F32Ptr, ee: F32Ptr, info: F32Ptr, wh: F32Ptr, wl: F32Ptr, dph: F32Ptr, dpl: F32Ptr,
                   dmh: F32Ptr, dml: F32Ptr, z: F32Ptr, plan: I32Ptr, n: Int64, m: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _f_vec_unit(t, Int(n), Int(m), dd, ee, info, wh, wl, dph, dpl, dmh, dml, z, plan)


def tdf_sign_kernel(z: F32Ptr, info: F32Ptr, plan: I32Ptr, n: Int64, m: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _f_sign_unit(t, Int(n), Int(m), z, info, plan)


def tdf_wout_kernel(wf: F32Ptr, w: F32Ptr, plan: I32Ptr, n: Int64, m: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _f_wout_unit(t, Int(n), Int(m), wf, w, plan)


def tdf_gather_kernel(wsrc: F32Ptr, zsrc: F32Ptr, w: F32Ptr, z: F32Ptr, n: Int64, m: Int64, b: Int64, il: Int64):
    var t = _gid()
    if t < Int(m) * (Int(n) + 1):
        _gather_unit(t, Int(n), Int(m), Int(b), Int(il), wsrc, zsrc, w, z)


def tdd_plan_kernel(d: T64W, e: T64W, plan: I32Ptr, ortol: T64W, n: Int64, nb: Int64):
    var b = _gid()
    if b < Int(nb):
        _d_plan_unit(b, Int(n), d, e, plan, ortol)


def tdd_scale_kernel(d: T64W, e: T64W, plan: I32Ptr, n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _d_scale_unit(t, Int(n), d, e, plan)


def tdd_count_kernel(d: T64W, e: T64W, plan: I32Ptr, n: Int64, nb: Int64, vl: UInt64, vu: UInt64):
    var b = _gid()
    if b < Int(nb):
        _d_count_unit(b, Int(n), d, e, plan, vl, vu)


def tdd_eig_kernel(d: T64W, e: T64W, plan: I32Ptr, lam: T64W, n: Int64, m: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _d_eig_unit(t, Int(n), Int(m), d, e, plan, lam)


def tdd_vec_kernel(d: T64W, e: T64W, plan: I32Ptr, lam: T64W, ortol: T64W, ws: T64W, z: T64W, n: Int64, m: Int64,
                   total: Int64):
    var t = _gid()
    if t < Int(total):
        _d_vec_unit(t, Int(n), Int(m), d, e, plan, lam, ortol, ws, z)


def tdd_sign_kernel(z: T64W, plan: I32Ptr, n: Int64, m: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _d_sign_unit(t, Int(n), Int(m), z, plan)


def tdd_wout_kernel(lam: T64W, w: T64W, plan: I32Ptr, n: Int64, m: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _d_wout_unit(t, Int(n), Int(m), lam, w, plan)


# ARRAYS ON THE DEVICE (lane w910a; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2). This directory's runs work in
# buffers of their own; an array the caller lent there (core/device_lent.mojo) is one device copy, or one gather, in the
# place of the one upload, and an answer of such a call one device copy, published, in the place of its one download. A host
# array and its answer pay one Bool test each.


def td_source[T: DType](ctx: DeviceContext, mut dst: DeviceBuffer[T], address: Int, count: Int, there: Bool) raises:
    """The `count` words at `address` (the caller's host memory, borrowed until the run's wait, or device memory) into dst,
    which holds as many; enqueued."""
    if there:
        var theirs = device_view[T](ctx, address, count)
        ctx.enqueue_copy(dst_buf=dst, src_buf=theirs)
        _ = theirs^  # a view: the caller owns the words past the run
        return
    ctx.enqueue_copy(dst_buf=dst, src_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=address))


def td_answer[T: DType](ctx: DeviceContext, words: DeviceBuffer[T], address: Int, count: Int, there: Bool,
                        dtype: Int) raises:
    """All `count` words of a run's buffer, which hold numbers of MEMBER dtype `dtype` one a word, to an answer at
    `address` in host memory or (there) in its own device memory; enqueued."""
    if there:
        var own = device_view[T](ctx, address, count)
        ctx.enqueue_copy(dst_buf=own, src_buf=words)
        _ = own^  # a view: the answer's owner keeps the words past the run
        publish_words(ctx, address, count, dtype)
        return
    ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=address), src_buf=words)


def tdl_gather_kernel[S: DType, T: DType](src: MutPointer[Scalar[S], MutAnyOrigin], first: MutPointer[Int64, MutAnyOrigin],
                                          dst: MutPointer[Scalar[T], MutAnyOrigin], n: Int64, given: Int64, total: Int64):
    """Word i of problem b: word first[b] + i of the caller's array, its bits or a float32's exact float64, 0 past the
    `given` words a problem has there (the entry's host gather, a word a thread)."""
    var t = _gid()
    if t < Int(total):
        var b = t // Int(n)
        var i = t - b * Int(n)
        var word = Scalar[T](0)
        if i < Int(given):
            var x = src.unsafe_load(Int(first.unsafe_load(b)) + i)
            comptime if S == T:
                word = rebind[Scalar[T]](x)
            else:
                word = rebind[Scalar[T]](f32_to_f64_bits(x.cast[DType.uint64]()))
        dst.unsafe_store(t, word)


def _gathered_there[S: DType, T: DType](ctx: DeviceContext, address: Int, count: Int, there: Bool, first: List[Int64],
                                        nb: Int, n: Int, given: Int, mut held: List[DeviceBuffer[DType.int64]]) raises \
        -> DeviceBuffer[T]:
    """The nb x n words of the problems gathered on the device from an array of `count` words on either side; enqueued."""
    var src = lent_words[S](ctx, address, count, there)
    var at = ctx.enqueue_create_buffer[DType.int64](nb)
    ctx.enqueue_copy(dst_buf=at, src_ptr=first.unsafe_ptr())
    var made = ctx.enqueue_create_buffer[T](max(nb * n, 1))
    if nb * n > 0:
        ctx.enqueue_function[tdl_gather_kernel[S, T]](
            src.unsafe_ptr(), at.unsafe_ptr(), made.unsafe_ptr(), Int64(n), Int64(given), Int64(nb * n),
            grid_dim=_grid(nb * n), block_dim=TD_TPB)
    ctx.synchronize()  # `first` and a host array's words were read by the uploads above
    held.append(at^)
    _ = src^
    return made^


def td_problems_there(mut run: TdRun, d: FnArray, d_there: Bool, e: FnArray, e_there: Bool, d_first: List[Int],
                      e_first: List[Int], nb: Int, n: Int, d_given: Int, e_given: Int, double: Bool) raises -> Bool:
    """The entry's gather when d or e lies on the device: the problems' words into `run.there32` or `run.there64` (d, then
    e), and whether every word of the two arrays is finite, asked where each lies."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var finite = _array_finite(ctx, d, d_there) and _array_finite(ctx, e, e_there)
    var firsts = List[Int64](capacity=2 * nb)
    for b in range(nb):  # small-loop(the batch's problems: an offset each, once per call)
        firsts.append(Int64(d_first[b]))
    var seconds = List[Int64](capacity=nb)
    for b in range(nb):  # small-loop(the batch's problems: an offset each, once per call)
        seconds.append(Int64(e_first[b]))
    var held = List[DeviceBuffer[DType.int64]]()
    if double:
        if d.dtype == FN_F64:
            run.there64.append(_gathered_there[DType.uint64, DType.uint64](ctx, d.address, d.count(), d_there, firsts, nb, n,
                                                                         d_given, held))
        else:
            run.there64.append(_gathered_there[DType.uint32, DType.uint64](ctx, d.address, d.count(), d_there, firsts, nb, n,
                                                                         d_given, held))
        if e.dtype == FN_F64:
            run.there64.append(_gathered_there[DType.uint64, DType.uint64](ctx, e.address, e.count(), e_there, seconds, nb, n,
                                                                         e_given, held))
        else:
            run.there64.append(_gathered_there[DType.uint32, DType.uint64](ctx, e.address, e.count(), e_there, seconds, nb, n,
                                                                         e_given, held))
    else:
        run.there32.append(_gathered_there[DType.float32, DType.float32](ctx, d.address, d.count(), d_there, firsts, nb, n,
                                                                        d_given, held))
        run.there32.append(_gathered_there[DType.float32, DType.float32](ctx, e.address, e.count(), e_there, seconds, nb, n,
                                                                        e_given, held))
    ctx.synchronize()
    _ = held^  # read by the gathers the wait ended
    _ = len(firsts)
    _ = len(seconds)
    return finite


def _array_finite(ctx: DeviceContext, x: FnArray, there: Bool) raises -> Bool:
    """Whether the float32 or float64 array x holds no infinity and no NaN, asked where it lies."""
    var count = x.count()
    if count == 0:
        return True
    if there:
        var found = lent_marks[DType.uint64](ctx, x.address, count) if x.dtype == FN_F64 else lent_marks(ctx, x.address, count)
        return (found & (LENT_NAN | LENT_INFINITE)) == 0
    if x.dtype == FN_F64:
        return host_all_finite_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=x.address), count)
    return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x.address), count)


# (w570: the borrowed buffer's pointer made mutable, as decomposition/estimator.mojo:399 and pca_fold.mojo:191 do)
@always_inline
def _dfp(buf: DeviceBuffer[DType.float32]) -> F32Ptr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _dip(buf: DeviceBuffer[DType.int32]) -> I32Ptr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _dwp(buf: DeviceBuffer[DType.uint64]) -> T64W:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def tdf_run_device(mut run: TdRun, mut fields: FnResult) raises:
    """Float32 problems on this library's GPU: one upload of the problems and the plan, the stages' launches, the
    counts read back once (select='v'), the refusal words read back once (vectors), the refused problems' fallback,
    one download of each output."""
    var nb = run.nb
    var n = run.n
    var total = nb * n
    var ctx = process_ctx[TD_CTX_SLOT]()
    var there = len(run.there32) == 2
    var answers = LentAnswers(there)
    # (the problems as given: read by the first stage and by the fallback, written by neither)
    var dsrc = run.there32[0] if there else ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var esrc = run.there32[1] if there else ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var ddb = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var eeb = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var planl = _plan_words(run)
    var planb = ctx.enqueue_create_buffer[DType.int32](len(planl))
    if total > 0 and not there:
        ctx.enqueue_copy(dst_buf=dsrc, src_ptr=_fp(run.d32))
        ctx.enqueue_copy(dst_buf=esrc, src_ptr=_fp(run.e32))
    ctx.enqueue_copy(dst_buf=planb, src_ptr=_ip(planl))
    var d0 = _dfp(dsrc)
    var e0 = _dfp(esrc)
    var dd = _dfp(ddb)
    var ee = _dfp(eeb)
    var plan = _dip(planb)
    if total > 0:
        ctx.enqueue_function[tdf_flush_kernel](d0, e0, dd, ee, Int64(n), Int64(total), grid_dim=_grid(total),
                                               block_dim=TD_TPB)
        ctx.enqueue_function[tdf_plan_kernel](dd, ee, plan, Int64(n), Int64(nb), grid_dim=_grid(nb),
                                              block_dim=TD_TPB)
        ctx.enqueue_function[tdf_scale_kernel](dd, ee, plan, Int64(n), Int64(total), grid_dim=_grid(total),
                                               block_dim=TD_TPB)
        if run.sel == TD_SELECT_VALUE:
            ctx.enqueue_function[tdf_count_kernel](dd, ee, plan, Int64(n), Int64(nb), run.vlh, run.vll, run.vuh,
                                                   run.vul, grid_dim=_grid(nb), block_dim=TD_TPB)
            ctx.enqueue_copy(dst_ptr=_ip(planl), src_buf=planb)
            ctx.synchronize()
    var m = _settle(run, _ip(planl))
    var shapes = _shapes(run, m)
    var w_at = answers.alloc(fields, 0, shapes[0])
    var z_at = answers.alloc(fields, 1, shapes[1]) if run.vectors and not run.stays else 0
    if m == 0 or nb == 0:
        ctx.synchronize()
        _ = dsrc^
        _ = esrc^
        _ = ddb^
        _ = eeb^
        _ = planb^
        return
    var vectors = run.vectors
    var infol = List[Float32](length=nb * TD_INFO, fill=Float32(0.0))
    for b in range(nb):  # small-loop(the batch's problems: the scale word of each, once per call)
        infol[b * TD_INFO] = Float32(1.0)
    var infob = ctx.enqueue_create_buffer[DType.float32](nb * TD_INFO)
    ctx.enqueue_copy(dst_buf=infob, src_ptr=_fp(infol))
    var whb = ctx.enqueue_create_buffer[DType.float32](total)
    var wlb = ctx.enqueue_create_buffer[DType.float32](total)
    var wfb = ctx.enqueue_create_buffer[DType.float32](total)
    var wb = ctx.enqueue_create_buffer[DType.float32](nb * m)
    var cells = nb * n * m if vectors else 1
    var zb = ctx.enqueue_create_buffer[DType.float32](cells)
    var info = _dfp(infob)
    var wh = _dfp(whb)
    var wl = _dfp(wlb)
    var wf = _dfp(wfb)
    var w = _dfp(wb)
    var z = _dfp(zb)
    var units = m + 4 if vectors else m
    var bt = nb * units
    if vectors:
        ctx.enqueue_function[tdf_bisect_kernel[True]](dd, ee, info, wh, wl, plan, Int64(n), Int64(m), Int64(units),
                                                      Int64(bt), grid_dim=_grid(bt), block_dim=TD_TPB)
        ctx.enqueue_function[tdf_value_kernel[True]](wh, wl, info, wf, plan, Int64(n), Int64(m), Int64(nb * m),
                                                     grid_dim=_grid(nb * m), block_dim=TD_TPB)
    else:
        ctx.enqueue_function[tdf_bisect_kernel[False]](dd, ee, info, wh, wl, plan, Int64(n), Int64(m), Int64(units),
                                                       Int64(bt), grid_dim=_grid(bt), block_dim=TD_TPB)
        ctx.enqueue_function[tdf_value_kernel[False]](wh, wl, info, wf, plan, Int64(n), Int64(m), Int64(nb * m),
                                                      grid_dim=_grid(nb * m), block_dim=TD_TPB)
    var dphb = ctx.enqueue_create_buffer[DType.float32](cells)
    var dplb = ctx.enqueue_create_buffer[DType.float32](cells)
    var dmhb = ctx.enqueue_create_buffer[DType.float32](cells)
    var dmlb = ctx.enqueue_create_buffer[DType.float32](cells)
    if vectors:
        ctx.enqueue_function[tdf_vec_kernel](dd, ee, info, wh, wl, _dfp(dphb), _dfp(dplb), _dfp(dmhb), _dfp(dmlb), z,
                                             plan, Int64(n), Int64(m), Int64(nb * m), grid_dim=_grid(nb * m),
                                             block_dim=TD_TPB)
        ctx.enqueue_function[tdf_sign_kernel](z, info, plan, Int64(n), Int64(m), Int64(nb * m),
                                              grid_dim=_grid(nb * m), block_dim=TD_TPB)
    ctx.enqueue_function[tdf_wout_kernel](wf, w, plan, Int64(n), Int64(m), Int64(nb * m), grid_dim=_grid(nb * m),
                                          block_dim=TD_TPB)
    var held = List[DeviceBuffer[DType.float32]]()
    var statuses = List[DeviceBuffer[DType.int32]]()
    var status_words = List[Int32]()
    if vectors:
        # the refusal words, read back once; each refused problem solved again by `eigh_op_tridiag` (the route's own
        # fallback) on the problem as given, its selected values and columns gathered over the stages' words
        ctx.enqueue_copy(dst_ptr=_fp(infol), src_buf=infob)
        ctx.enqueue_copy(dst_ptr=_ip(planl), src_buf=planb)
        ctx.synchronize()
        var refused = 0
        for b in range(nb):  # small-loop(the batch's problems: one refusal word each, once per call)
            if planl[b * TD_PLAN + 1] == 0 and infol[b * TD_INFO + 2] != Float32(0.0):
                refused += 1
        if refused > 0:
            status_words = List[Int32](length=refused, fill=Int32(0))
            var gate = ctx.enqueue_create_buffer[DType.int32](1)
            gate.enqueue_fill(Int32(0))
            # one scratch for every fallback solve (they run in queue order), held with them to the drain below
            var scratch = ctx.enqueue_create_buffer[DType.float32](eigh_op_tridiag_words(n))
            var r = 0
            for b in range(nb):  # driver-loop: over the refused problems (one fallback solve each)
                if planl[b * TD_PLAN + 1] != 0 or infol[b * TD_INFO + 2] == Float32(0.0):
                    continue
                # (the problem as given is on the device already; the solve only reads it)
                var db1 = dsrc.create_sub_buffer[DType.float32](b * n, n)
                var eb1 = esrc.create_sub_buffer[DType.float32](b * n, n)
                var wfull = ctx.enqueue_create_buffer[DType.float32](n)
                var zfull = ctx.enqueue_create_buffer[DType.float32](n * n)
                var status = ctx.enqueue_create_buffer[DType.int32](1)
                eigh_op_tridiag(ctx, gate, db1, eb1, wfull, zfull, status, n, _dfp(scratch))
                var il = Int(planl[b * TD_PLAN + 2])
                ctx.enqueue_function[tdf_gather_kernel](_dfp(wfull), _dfp(zfull), w, z, Int64(n), Int64(m), Int64(b),
                                                        Int64(il), grid_dim=_grid(m * (n + 1)), block_dim=TD_TPB)
                ctx.enqueue_copy(dst_ptr=_ip(status_words).unsafe_offset(r), src_buf=status)
                held.append(db1^)
                held.append(eb1^)
                held.append(wfull^)
                held.append(zfull^)
                statuses.append(status^)
                r += 1
            statuses.append(gate^)
            held.append(scratch^)
    td_answer(ctx, wb, w_at, nb * m, there, FN_F32)
    if vectors:
        if run.stays:
            run.kept.append(zb.copy())
        else:
            td_answer(ctx, zb, z_at, cells, there, FN_F32)
    ctx.synchronize()
    for r in range(len(status_words)):  # small-loop(the refused problems' status words)
        if status_words[r] != 0:
            raise Error(_NOT_CONVERGED)
    answers.give(fields)
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = dsrc^
    _ = esrc^
    _ = ddb^
    _ = eeb^
    _ = planb^
    _ = infob^
    _ = whb^
    _ = wlb^
    _ = wfb^
    _ = wb^
    _ = zb^
    _ = dphb^
    _ = dplb^
    _ = dmhb^
    _ = dmlb^
    _ = held^
    _ = statuses^
    _ = len(planl)
    _ = len(infol)


def tdd_run_device(mut run: TdRun, mut fields: FnResult) raises:
    """Float64 problems on this library's GPU (core/tridiag64.mojo over float64 words: soft binary64 on Apple): one
    upload, the stages' launches, the counts read back once (select='v'), one download of each output."""
    var nb = run.nb
    var n = run.n
    var total = nb * n
    var ctx = process_ctx[TD_CTX_SLOT]()
    var there = len(run.there64) == 2
    var answers = LentAnswers(there)
    var db = run.there64[0] if there else ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
    var eb = run.there64[1] if there else ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
    var planl = _plan_words(run)
    var planb = ctx.enqueue_create_buffer[DType.int32](len(planl))
    var ortolb = ctx.enqueue_create_buffer[DType.uint64](max(nb, 1))
    if total > 0 and not there:
        ctx.enqueue_copy(dst_buf=db, src_ptr=_wp(run.d64))
        ctx.enqueue_copy(dst_buf=eb, src_ptr=_wp(run.e64))
    ctx.enqueue_copy(dst_buf=planb, src_ptr=_ip(planl))
    var d = _dwp(db)
    var e = _dwp(eb)
    var plan = _dip(planb)
    var ortol = _dwp(ortolb)
    if total > 0:
        ctx.enqueue_function[tdd_plan_kernel](d, e, plan, ortol, Int64(n), Int64(nb), grid_dim=_grid(nb),
                                              block_dim=TD_TPB)
        ctx.enqueue_function[tdd_scale_kernel](d, e, plan, Int64(n), Int64(total), grid_dim=_grid(total),
                                               block_dim=TD_TPB)
        if run.sel == TD_SELECT_VALUE:
            ctx.enqueue_function[tdd_count_kernel](d, e, plan, Int64(n), Int64(nb), run.vl64, run.vu64,
                                                   grid_dim=_grid(nb), block_dim=TD_TPB)
            ctx.enqueue_copy(dst_ptr=_ip(planl), src_buf=planb)
            ctx.synchronize()
    var m = _settle(run, _ip(planl))
    var shapes = _shapes(run, m)
    var w_at = answers.alloc(fields, 0, shapes[0])
    var z_at = answers.alloc(fields, 1, shapes[1]) if run.vectors else 0
    if m == 0 or nb == 0:
        ctx.synchronize()
        _ = db^
        _ = eb^
        _ = planb^
        _ = ortolb^
        return
    var lamb = ctx.enqueue_create_buffer[DType.uint64](nb * m)
    var wb = ctx.enqueue_create_buffer[DType.uint64](nb * m)
    var cells = nb * n * m if run.vectors else 1
    var zb = ctx.enqueue_create_buffer[DType.uint64](cells)
    var wsb = ctx.enqueue_create_buffer[DType.uint64](nb * m * T64_WS_PER_POINT * n if run.vectors else 1)
    var lam = _dwp(lamb)
    var w = _dwp(wb)
    var z = _dwp(zb)
    ctx.enqueue_function[tdd_eig_kernel](d, e, plan, lam, Int64(n), Int64(m), Int64(nb * m), grid_dim=_grid(nb * m),
                                         block_dim=TD_TPB)
    if run.vectors:
        ctx.enqueue_function[tdd_vec_kernel](d, e, plan, lam, ortol, _dwp(wsb), z, Int64(n), Int64(m), Int64(nb * m),
                                             grid_dim=_grid(nb * m), block_dim=TD_TPB)
        ctx.enqueue_function[tdd_sign_kernel](z, plan, Int64(n), Int64(m), Int64(nb * m), grid_dim=_grid(nb * m),
                                              block_dim=TD_TPB)
    ctx.enqueue_function[tdd_wout_kernel](lam, w, plan, Int64(n), Int64(m), Int64(nb * m), grid_dim=_grid(nb * m),
                                          block_dim=TD_TPB)
    td_answer(ctx, wb, w_at, nb * m, there, FN_F64)
    if run.vectors:
        td_answer(ctx, zb, z_at, cells, there, FN_F64)
    ctx.synchronize()
    answers.give(fields)
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = db^
    _ = eb^
    _ = planb^
    _ = ortolb^
    _ = lamb^
    _ = wb^
    _ = zb^
    _ = wsb^
    _ = len(planl)
