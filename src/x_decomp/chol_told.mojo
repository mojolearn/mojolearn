# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CHOLESKY FACTORIZATION THAT IS KEPT, ITS SOLVES, AND THE RECIPROCAL CONDITION NUMBER IT GIVES (linalg.solve with
assume_a='pos'): x_decomp/lu_told.mojo's sequence with the factor of a symmetric positive definite matrix, whose estimate of
|A^-1| is that file's `inverse_size` over this factor, as LAPACK's pocon follows potrf.

  the CPU column   the Cholesky estimator's factor with no ridge and its solve, by the linalg table (LIN_OP_CHOL_FACTOR, _SOLVE:
                   linalg.cho_factor's and cho_solve's body)
  a GPU column     the same body on matrices that stay on the device (XD_DEV_CHOL, XD_DEV_CHO_SOLVE)

CARE: once per matrix of a call. No state."""
from std.memory import bitcast
from core.entry_table import EntryRef, entry_ref_call
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from x_decomp.decomp_kit_run import DKit
from x_decomp.descriptor_schema import XD_DEV_CHOL, XD_DEV_CHO_SOLVE
from x_decomp.linalg_ops_lowbit_run import LIN_OP_CHOL_FACTOR, LIN_OP_CHOL_SOLVE
from x_decomp.lu_told import ToldFactor, inverse_size, made_inverse_size, matrix_size, reciprocal_condition


struct CholKept(Movable, ToldFactor):
    """The factor of one symmetric n x n matrix (module note). `info`: the leading minor that is not positive definite, 0 where there
    is none."""
    var n: Int
    var l: Int         # the factor, a matrix of the kit
    var info: Int
    var lin: EntryRef  # the linalg table (the CPU column's)

    def __init__(out self, mut kit: DKit, lin: EntryRef, am: Int) raises:
        """`am`: the whole symmetric matrix, both its triangles, a matrix of the kit."""
        var n = kit.nrows(am)
        var l: Int
        var info: Int
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            l = kit.zeros(n, n)
            var scalars = List[Float64](length=4, fill=Float64(0.0))
            var addresses: List[Int] = [kit.at(am), kit.at(l), Int(scalars.unsafe_ptr())]
            var no_ridge = Int(bitcast[DType.int64](Float64(0.0)))
            var params: List[Int] = [n, no_ridge, 0]
            info = entry_ref_call(lin, LIN_OP_CHOL_FACTOR, addresses, params, List[Float64]())
            _ = len(scalars)  # written through its address above
        else:
            l = kit.device_output(n, n)
            var a_there = kit.device(am)
            info = kit.xd(XD_DEV_CHOL, List[Int](), [a_there, kit.matrices[l].device, n], List[Float64]())
        self.n = n
        self.l = l
        self.info = info
        self.lin = lin

    def order(self) -> Int:
        return self.n

    def solve(self, mut kit: DKit, bm: Int, turned: Bool, refine: Bool) raises -> Int:
        """x of A x = b for the kit's matrix bm, a new one; A is its own transpose, and nothing refines."""
        var nrhs = kit.ncols(bm)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var x = kit.zeros(self.n, nrhs)
            var addresses: List[Int] = [kit.at(self.l), kit.at(bm), kit.at(x)]
            var params: List[Int] = [self.n, nrhs, 0, 0, 0, 0, 0]
            _ = entry_ref_call(self.lin, LIN_OP_CHOL_SOLVE, addresses, params, List[Float64]())
            return x
        else:
            var x = kit.device_output(self.n, nrhs)
            var b_there = kit.device(bm)  # before the list: kit.device may grow kit.matrices under a reference into it
            _ = kit.xd(XD_DEV_CHO_SOLVE, List[Int](), [kit.matrices[self.l].device, b_there, kit.matrices[x].device, self.n, nrhs],
                       List[Float64]())
            return x


def chol_told_solve(mut kit: DKit, lin: EntryRef, am: Int, bm: Int, tell: Bool, mut info: Int, mut rcond: Float64,
                    inverts: Bool = False) raises -> Int:
    """x (n x nrhs) of A x = b for the kit's symmetric matrix am; `info` the factor's, x then meaning nothing; `rcond` (`tell`) the
    reciprocal condition number of A, by x itself where b is the identity (`inverts`)."""
    var size = matrix_size(kit, am, False) if tell else 0.0
    var factor = CholKept(kit, lin, am)
    info = factor.info
    if info != 0:
        return bm
    var x = factor.solve(kit, bm, False, False)
    if tell:
        rcond = reciprocal_condition(size, made_inverse_size(kit, x) if inverts else inverse_size(kit, factor, False))
    return x
