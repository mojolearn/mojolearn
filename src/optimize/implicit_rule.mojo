# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE IMPLICIT FUNCTION RULE AT A MAXIMUM OF A FEW NUMBERS (lane w1325), out of the two places of bayesopt/ that had it each.

z stands where the gradient of f(z; data) in z is 0 and f is largest, so with H = d2f / dz2 a gradient b in z is worth
    d / de [the gradient of f in the data, at z + e l],    -H l = b.
A family gives H as a product, d (gradient r) / d (number q), exact or by the central difference of two exact gradients, and takes the
last derivative itself, by the two gradients at z + e l and z - e l: `implicit_way` is l, `implicit_step` e. A number held at an end of its
range stays there: it is not among the ones the system is made of.

WHO DOES NOT CALL IT, AND WHY: a system with a structure is solved by the structure, which is the family's own mathematics: an
observation's corrections taken out one by one (odr/adjoint_cells.mojo), stages in time (control/traj_cells.mojo), a tangent space of a
manifold without a matrix (manifoldopt/solve_cells.mojo), the indefinite system of a cone program (cvxlayers/adjoint_body.mojo), a plan's two
sets of weights (ot/adjoint.mojo), and the solvers' rules, which are recorded programs (optimize/rules_solvers.mojo).

NOT THE SAME THING AS autograd/function_rule_implicit.mojo (lane w1376), and so no caller of it: that module writes the theorem's
steps as NODES OF A RULE'S PROGRAM (session operations in float32, the library's solve as a node, a guard the session computes when it
records); this one computes l itself, in Float64 on the host, by a Cholesky factor of a few numbers, for families whose gradient is
a kernel's answer and no recorded program. The mathematics is one; the two forms share no statement that could be one body.

Host, once a gradient; at most a few dozen numbers. No state."""
from cholesky.chol_cell import chol_factor64, chol_solve64

#: how far a point of a difference lies from its middle, as a part of a number's own range: about 1e-8 of the third derivative is left out
#: and 1e-13 of rounding times the problem's condition, below the float32 an answer is given in
comptime IMPLICIT_SHARE = 0.000244140625  # 2^-12


def implicit_way[F: def(Int, Int) -> Float64](ref product: F, free: List[Int], given: List[Float64], first: Int, width: Int,
                                              refusal: String) raises -> List[Float64]:
    """l of the module note, `width` numbers, 0 at every one that is not among `free`. `product(r, q)`: twice the entry of H of the free
    numbers r and q; the two places of an entry are evened. `given`: b, from `first` on. `refusal`: what is raised where -H is not positive
    definite, so that z is no single maximum."""
    var way = List[Float64](length=max(width, 1), fill=0.0)
    var size = len(free)
    if size == 0:
        return way^
    var curve = List[Float64](length=size * size, fill=0.0)
    var right = List[Float64](capacity=size)
    for r in range(size):  # small-loop(a system of the free numbers)
        right.append(given[first + free[r]])
        for q in range(size):  # small-loop(its row)
            var part = -0.25 * product(r, q)  # (half of the entry, and half of its mirror)
            curve[r * size + q] += part
            curve[q * size + r] += part
    if chol_factor64(curve, size, size) != 0:
        raise Error(refusal)
    chol_solve64(curve, size, size, right)
    for r in range(size):  # small-loop(as above)
        way[free[r]] = right[r]
    return way^


def implicit_step(most: Float64) -> Float64:
    """e of the module note: the number that moves most, `most` along l in parts of its range, moves by IMPLICIT_SHARE; 0 where nothing moves."""
    return IMPLICIT_SHARE / most if most > 0.0 else 0.0
