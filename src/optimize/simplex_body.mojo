# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT THE FLOAT64 METHODS OF ONE LINEAR PROGRAM SHARE (scipy.optimize.linprog): the layout of a basis's words, the
chunk of a fold that many threads share, and what every method publishes after its solve. The methods are
optimize/primal_simplex_body.mojo (whose body stood here until audit w996a), dual_simplex_body.mojo, ipm_body.mojo
and milp_body.mojo.

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub

NUMBERS. Every value is a binary64 number held as its UInt64 word (core/d64_words.mojo, lane cov-nf-c): on the host
each operation is the native double operation (the products `identical_mul64`, never fused), in a kernel on Apple it
is core/soft_f64.mojo's correctly rounded integer arithmetic; IEEE-754 fixes add, sub, mul and div, so both spellings
give the same word and the device columns equal the host column, Apple included (Metal has no Float64). The caller's
float64 arrays are read and written in place as words (a bitcast): no conversion. A NaN output is the one canonical
quiet word (`dcanon`) on every column. No allocation, no launch, no Python.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_NAN, dadd, dsub, dmul, dlt, dgt, dneg, dcanon, dfrom_int, disnan,
)
from optimize.words import LI_STATUS, LI_ITER, LI_FUN, LI_PRI, LI_DUA, LI_GAP, LI_RESTARTS
from optimize.words import LP_SUCCESS, LP_NUMERICAL
from optimize.words import LI_SOLVER  # lane w747: the info row names the solver that ran

#: binary64 numbers as their words (the caller's float64 arrays, read in place)
comptime PW = MutPointer[UInt64, MutAnyOrigin]
#: the Int32 words (the plan, the basis), the type optimize/linalg_body.mojo names PI too. Stated here (lane w747a)
#: so the float64 linear-program bodies import only the floor, optimize/words.mojo and each other: another family
#: runs them inside its own kernels (QuantileRegressor's linear program, x_linear/quantile_lp.mojo), and
#: linalg_body.mojo brings the float32 solvers of this family with it
comptime PI = MutPointer[Int32, MutAnyOrigin]


struct LpWords[D: DType](ImplicitlyCopyable, Movable):
    """A BLOCK OF A LINEAR PROGRAM'S WORDS, AND THE ONE PLACE THEY ARE READ AND WRITTEN (lane w1006): the cells of every
    method of the family (this file's, primal_simplex_body.mojo, dual_simplex_body.mojo, ipm_body.mojo, milp_body.mojo,
    lp_body.mojo) take their workspace and the caller's arrays as these and name a word by its place, `ws[at]`; the raw
    pointer is touched in the methods below and nowhere else. A kernel's argument or a host list's address becomes one
    where it is handed to a cell (the constructor is implicit), so no launch changes its arguments.
    Cost: none. One pointer, no check, every method inlined: a read is the load and a write the store the cells had. The
    field is MutUntrackedOrigin, as a struct field must be (AGENTS.md part 6); the owner is the caller's, as it was."""

    var at: MutPointer[Scalar[Self.D], MutUntrackedOrigin]

    @always_inline
    @implicit
    def __init__(out self, at: MutPointer[Scalar[Self.D], MutAnyOrigin]):
        self.at = at.unsafe_origin_cast[MutUntrackedOrigin]()

    @always_inline
    def __getitem__(self, k: Int) -> Scalar[Self.D]:
        return self.at[unsafe_offset=k]

    @always_inline
    def __setitem__(self, k: Int, v: Scalar[Self.D]):
        self.at[unsafe_offset=k] = v

    @always_inline
    def words_from(self, k: Int) -> Self:
        """The same block from its word k on."""
        var rest = self
        rest.at = self.at.unsafe_offset(k)
        return rest

    @always_inline
    def raw(self) -> MutPointer[Scalar[Self.D], MutAnyOrigin]:
        """The pointer a kernel's argument is (a driver takes a buffer's once and hands it to every launch)."""
        return self.at.unsafe_origin_cast[MutAnyOrigin]()


#: the blocks the cells take: binary64 words, Int32 words, float32 words ('pdlp')
comptime VW = LpWords[DType.uint64]
comptime VI = LpWords[DType.int32]
comptime VF = LpWords[DType.float32]


@always_inline
def lp_slice(block: VW, pw: VI, bidx: Int, stride: Int) -> VW:
    """Problem bidx's part of one of the call's arrays; `stride` the plan word (SW_*) that holds its elements between
    consecutive problems (0: every problem's one block)."""
    return block.words_from(bidx * Int(pw[stride]))


#: 1e300, the bound beyond which a bound is infinite (the word of Float64(1.0e300))
comptime SX_INF = UInt64(0x7E37E43C8800759C)


@always_inline
def _finite(v: D64) -> Bool:
    return dgt(v, dneg(SX_INF)) and dlt(v, SX_INF)


@fieldwise_init
struct SxLayout(ImplicitlyCopyable, Movable):
    """One problem's sizes (`rows` of the basis, `cols` columns of the rows' block) and the offsets of its numbers in
    the UInt64 slice (Int words only: no pointer field)."""
    var rows: Int
    var cols: Int
    var s: Int
    var rhs: Int
    var sign: Int  # a row vector the methods work in (optimize/dual_simplex_body.mojo `DsLayout.tmp`)
    var binv: Int
    var xb: Int
    var cost: Int
    var pi: Int
    var col: Int
    var vals: Int
    var lu: Int  # the factors of the basis, rows x rows


@always_inline
def lp_width(count: Int) -> Int:
    """THE CHUNK OF A FOLD (lane w996; docs/plans/OPEN_WORK_0.9.2.md E3): the terms one thread folds of a sum of
    `count` terms that many device threads share: the least power of two whose square is at least `count`, so a
    chunk's fold and the fold of the chunks' partial sums are each at most about the square root of the sum. A rule
    of the count alone. A sum cut this way is THE BLOCKED FOLD: each chunk's terms ascending from +0, then the
    chunks' partial sums ascending; every column runs these statements, so the words are the same."""
    var w = 1
    while w * w < count:  # small-loop(at most 31 doublings)
        w = w * 2
    return w


@always_inline
def lp_chunks(count: Int) -> Int:
    """The chunks of a blocked fold over `count` terms (at least one)."""
    if count < 1:
        return 1
    var w = lp_width(count)
    return (count + w - 1) // w


@always_inline
def _layout_at(base: Int, rows: Int, cols: Int) -> SxLayout:
    """The layout whose words begin at word `base` of the slice (lane w996: a method that keeps this layout behind
    words of its own, the interior-point method's crossover, addresses both through one pointer)."""
    var s = base
    var rhs = s + rows * cols
    var sign = rhs + rows
    var binv = sign + rows
    var xb = binv + rows * rows
    var cost = xb + rows
    var pi = cost + cols
    var col = pi + rows
    var vals = col + rows
    var lu = vals + cols
    return SxLayout(rows, cols, s, rhs, sign, binv, xb, cost, pi, col, vals, lu)


@always_inline
def lp64_publish(status: Int, nit: Int, w: D64, dua: D64, gap: D64, solver: Int, n: Int, mub: Int, meq: Int, cb: VW,
                 aubb: VW, bubb: VW, aeqb: VW, beqb: VW, lbb: VW, ubb: VW, xob: VW, db: VW, bnd: VW, ib: VW):
    """What every float64 method of linprog publishes after its solve (lane w747: the primal simplex's own lines,
    moved here unchanged so the dual simplex, optimize/dual_simplex_body.mojo, and the interior-point method,
    optimize/ipm_body.mojo, publish through the same words): from x (`xob`) and the rows' marginals (`db`, already
    written) the residuals, the bounds' blocks `bnd`, fun and the info row, whose LI_SOLVER names the body that ran.
    `status` 0 is solved; `w`, `dua`, `gap` the method's primal, dual and gap figures."""
    # the residuals b - A x on the caller's data (scipy's slack and con), each row folded ascending
    var m = mub + meq
    for i in range(m):  # native data loop (over the constraint rows)
        lp64_row_cell(i, n, mub, meq, aubb, bubb, aeqb, beqb, xob, db)
    # lane w641 (T1 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): scipy's lower / upper (its HiGHS result's
    # residual and marginals of the bounds), after every problem's row block (at batch * 2 m + bidx * 4 n): x - lb,
    # ub - x, then the reduced cost r_j = c_j - sum_i A_ub[i, j] lam_i - sum_k A_eq[k, j] nu_k (lam, nu the row
    # marginals above, d fun / d b) split by its sign: d fun / d lb_j = r_j where r_j > 0, d fun / d ub_j = r_j where
    # r_j < 0, else 0 (NaN unless solved, as the rows' marginals). Every fold ascending; one pass per variable
    for j in range(n):  # native data loop (over the variables)
        lp64_var_cell(j, status == 0, n, mub, meq, cb, aubb, aeqb, lbb, ubb, xob, db, bnd)
    lp64_info_cell(status, nit, w, dua, gap, solver, n, cb, xob, ib)


@always_inline
def lp64_row_cell(i: Int, n: Int, mub: Int, meq: Int, aubb: VW, bubb: VW, aeqb: VW, beqb: VW, xob: VW, db: VW):
    """Row i's residual b_i - (A x)_i into db[m + i], the row folded ascending (lane w996: `lp64_publish`'s own lines,
    one row a call, so a device thread a row writes what the one thread wrote)."""
    var m = mub + meq
    var src = aeqb.words_from((i - mub) * n)  # no conditional expression between two pointers (nf-integrate-1 trap 1)
    var bi = D64_ZERO
    if i < mub:
        src = aubb.words_from(i * n)
        bi = bubb[i]
    else:
        bi = beqb[i - mub]
    var acc = D64_ZERO
    for j in range(n):  # native data loop (over row i, ascending)
        acc = dadd(acc, dmul(src[j], xob[j]))
    db[m + i] = dcanon(dsub(bi, acc))


@always_inline
def lp64_var_cell(j: Int, solved: Bool, n: Int, mub: Int, meq: Int, cb: VW, aubb: VW, aeqb: VW, lbb: VW, ubb: VW,
                  xob: VW, db: VW, bnd: VW):
    """Variable j's four words of the bounds' block (`lp64_publish`'s own lines, one variable a call)."""
    if True:  # (one level in: these lines keep the form the fault arm t1_bound_marginals_swapped.patch names)
        bnd[j] = dcanon(dsub(xob[j], lbb[j]))
        bnd[n + j] = dcanon(dsub(ubb[j], xob[j]))
        if solved:
            var r = cb[j]
            for i in range(mub):  # native data loop (over the inequality rows, ascending)
                r = dsub(r, dmul(aubb[i * n + j], db[i]))
            for k in range(meq):  # native data loop (over the equality rows, ascending)
                r = dsub(r, dmul(aeqb[k * n + j], db[mub + k]))
            r = dcanon(r)
            bnd[2 * n + j] = r if dgt(r, D64_ZERO) else D64_ZERO
            bnd[3 * n + j] = r if dlt(r, D64_ZERO) else D64_ZERO
        else:
            bnd[2 * n + j] = D64_NAN
            bnd[3 * n + j] = D64_NAN


@always_inline
def lp64_info_cell(status: Int, nit: Int, w: D64, dua: D64, gap: D64, solver: Int, n: Int, cb: VW, xob: VW, ib: VW):
    """fun (the costs against x, ascending) and the info row (`lp64_publish`'s own lines)."""
    var fun = D64_ZERO
    for j in range(n):  # native data loop (over the variables, ascending)
        fun = dadd(fun, dmul(cb[j], xob[j]))
    # (a NaN in x, of data whose products overflow, makes fun NaN whatever the cost: never "optimal")
    var code = LP_SUCCESS if status == 0 else status
    if code == LP_SUCCESS and disnan(fun):
        code = LP_NUMERICAL
    ib[LI_STATUS] = dfrom_int(code)
    ib[LI_ITER] = dfrom_int(nit)
    ib[LI_FUN] = dcanon(fun)
    ib[LI_PRI] = dcanon(w)
    ib[LI_DUA] = dcanon(dua)
    ib[LI_GAP] = dcanon(gap)
    ib[LI_RESTARTS] = D64_ZERO
    ib[LI_SOLVER] = dfrom_int(solver)
