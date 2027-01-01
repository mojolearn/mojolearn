# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE LU FACTORIZATION THAT IS KEPT, ITS SOLVES, AND THE RECIPROCAL CONDITION NUMBER IT GIVES (linalg.solve's sequence of one
matrix, over the kit of x_decomp/decomp_kit_run.mojo: a device's pool matrices, or the host column's words; the same operations in
the same order on both).

  LuKept          the factor of a matrix where the image keeps one: the resident pair (its LU and pivots stay on the device), else
                  the kit's factor
  lu_told_solve   x of A x = b or A^T x = b, and where it is asked for 1 / (|M| |M^-1|) in the 1-norm, M the system's matrix

THE ESTIMATE of |M^-1| is Hager's (SIAM J. Sci. Stat. Comput. 5, 1984) as Higham's algorithm takes it (ACM TOMS 14, 1988): |M^-1 x| of
an x of size 1 is a lower bound; the sign vector of the answer, sent through M^-T, says which unit vector gives a larger one; at most
five steps, and one more solve of a vector of alternating signs against the matrices that mislead the steps. No product with an inverse
is formed: four or five solves of one right-hand side with the factor the call has. M's own norm is one pass over the words that are
there already, and so is |M^-1| where the call makes the inverse itself (linalg.inv: `made_inverse_size`).

CARE: once per matrix of a call, after its factor. No state."""
from std.math import inf
from x_decomp.decomp_kit_run import (
    DKit, DK_ABS, DK_HAS_QFIX_FLAGS, DK_HAS_S_FLAGS, DK_SCALE, DK_SUB,
)
from x_decomp.descriptor_schema import XD_DEV_LU_FACTOR_IN
from x_decomp.linalg_decomp_run import ld_dev_lu_solve_pair_run, ld_lu_solve_run

#: Higham's bound on the steps
comptime _STEPS = 5


trait ToldFactor:
    """A factor that is kept, as the estimate asks of it."""

    def order(self) -> Int:
        """n of the n x n matrix."""
        ...

    def solve(self, mut kit: DKit, bm: Int, turned: Bool, refine: Bool) raises -> Int:
        """x of A x = b (`turned`: A^T x = b) for the kit's matrix bm, a new one."""
        ...


struct LuKept(Movable, ToldFactor):
    """The factor of one n x n matrix (module note). `singular`: the first exactly zero diagonal's number, 0 for a regular one."""
    var n: Int
    var resident: Bool
    var refines: Bool  # (a fast build's one refinement step, of a system that is not turned)
    var singular: Int
    var a: Int         # the matrix, for a refining solve
    var lu: Int        # the factor: a pool id (resident), or a matrix of the kit
    var piv: Int       # its pivots: a pool id, or an int store of the kit

    def __init__(out self, mut kit: DKit, am: Int) raises:
        """`am`: a matrix of the kit, on either side. The kit owns every word."""
        self.n = kit.nrows(am)
        self.a = am
        var routes = kit.flags(DK_HAS_S_FLAGS)
        self.resident = (routes & 12) != 0
        if self.resident:
            self.refines = (routes & 4) != 0
            var factor = kit.device_output(self.n, self.n)
            var pivots = kit.device_output(self.n, 1)
            self.lu = kit.matrices[factor].device
            self.piv = kit.matrices[pivots].device
            var info = kit.zeros(1, 1)
            var whole = kit.device(am)
            var addresses: List[Int] = [kit.at(info)]
            _ = kit.xd(XD_DEV_LU_FACTOR_IN, addresses, [whole, self.lu, self.piv, self.n], List[Float64]())
            self.singular = Int(kit.word(info))
        else:
            self.refines = (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0
            var made = kit.lu(am)
            self.lu = made[0]
            self.piv = made[1]
            self.singular = made[2]

    def order(self) -> Int:
        return self.n

    def solve(self, mut kit: DKit, bm: Int, turned: Bool, refine: Bool) raises -> Int:
        """x of A x = b (`turned`: A^T x = b) for the kit's matrix bm, a new one."""
        if self.resident:
            return ld_dev_lu_solve_pair_run(kit, kit.device(self.a), self.lu, self.piv, bm, refine and not turned, turned)
        return ld_lu_solve_run(kit, self.lu, kit.iaddr(self.piv), bm, 1 if turned else 0, self.a if refine and not turned else -1)


def _size(mut kit: DKit, v: Int) raises -> Float64:
    """The sum of the magnitudes of a column."""
    var sizes = kit.ew(DK_ABS, v)
    return kit.total_word(sizes)


def matrix_size(mut kit: DKit, am: Int, turned: Bool) raises -> Float64:
    """The 1-norm of the kit's matrix am, or (`turned`) of its transpose. The magnitudes are let go before it returns."""
    var sizes = kit.ew(DK_ABS, am)
    var sums = kit.rowsum(sizes) if turned else kit.colsum(sizes)
    var most = kit.reduce(sums, 1)
    var size = kit.word(most)
    var held = kit.release_device(sizes)
    if held >= 0:
        kit.dev_free(held)
    return size


def inverse_size[F: ToldFactor](mut kit: DKit, factor: F, turned: Bool) raises -> Float64:
    """An estimate, never above it but for rounding, of the 1-norm of A^-1, or (`turned`) of A^-T (module note), over any factor of A
    (x_decomp/chol_told.mojo has the other one). Infinite where a solve overflows."""
    var n = factor.order()
    var start = kit.const(Float32(1.0) / Float32(n), n, 1)
    var v = factor.solve(kit, start, turned, False)
    var size = _size(kit, v)
    if not (size < inf[DType.float64]()):
        return inf[DType.float64]()
    if n == 1:
        return size
    var signs = kit.neg_signs(v)
    var last = -1
    for _ in range(_STEPS):  # driver-loop: over the steps of the estimate
        var slopes = factor.solve(kit, signs, not turned, False)
        var steep = kit.ew(DK_ABS, slopes)
        var against = kit.ew(DK_SCALE, steep, scalar=-1.0)
        var places = kit.argmin_all(against)
        if kit.size(places) == 0:  # (a NaN: the solve overflowed)
            return inf[DType.float64]()
        var best = Int(kit.word(places, 0))
        if best == last:
            break
        last = best
        var unit = kit.zeros(n, 1)
        kit.ptr(unit)[unsafe_offset=best] = Float32(1.0)
        v = factor.solve(kit, unit, turned, False)
        var found = _size(kit, v)
        if not (found < inf[DType.float64]()):
            return inf[DType.float64]()
        if found <= size:
            break
        size = found
        var now = kit.neg_signs(v)
        var turns = kit.ew(DK_SUB, now, signs)
        var turned_most = kit.reduce(turns, 0)
        if kit.word(turned_most) == 0.0:  # (the signs of the step before: so would the next step be)
            break
        signs = now
    var other = kit.zeros(n, 1)
    var words = kit.ptr(other)
    for i in range(n):  # small-loop(one word a row, once per matrix)
        var word = Float32(1.0) + Float32(i) / Float32(n - 1)
        words[unsafe_offset=i] = word if i % 2 == 0 else -word
    v = factor.solve(kit, other, turned, False)
    var found = 2.0 * _size(kit, v) / Float64(3 * n)
    if not (found < inf[DType.float64]()):
        return inf[DType.float64]()
    return max(size, found)


def made_inverse_size(mut kit: DKit, x: Int) raises -> Float64:
    """The 1-norm of A^-1 where the call has made it, the kit's matrix x (linalg.inv's solve of the identity): one pass over its words,
    where the estimate takes up to a dozen solves, each with its waits. Infinite where one of them is no finite number."""
    var size = matrix_size(kit, x, False)
    return size if size < inf[DType.float64]() else inf[DType.float64]()


def reciprocal_condition(size: Float64, inverse: Float64) -> Float64:
    """1 / (|M| |M^-1|); 0 where the product is past every number."""
    var product = size * inverse
    if not (product < inf[DType.float64]()) or product <= 0.0:
        return 0.0
    return 1.0 / product


def lu_told_solve(mut kit: DKit, am: Int, bm: Int, turned: Bool, tell: Bool, mut info: Int, mut rcond: Float64,
                  inverts: Bool = False) raises -> Int:
    """x (n x nrhs) of the kit's matrices A x = b, or (`turned`) A^T x = b; `info` the factor's `singular`, x then meaning nothing;
    `rcond` (`tell`) the reciprocal condition number of the system's matrix. `inverts`: b is the identity, so x is the inverse, whose
    norm is read from it."""
    var size = matrix_size(kit, am, turned) if tell else 0.0
    var factor = LuKept(kit, am)
    info = factor.singular
    if info != 0:
        return bm
    var x = factor.solve(kit, bm, turned, factor.refines)
    if tell:
        rcond = reciprocal_condition(size, made_inverse_size(kit, x) if inverts else inverse_size(kit, factor, turned))
    return x
