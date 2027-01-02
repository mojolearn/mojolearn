# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RATES OF THE FINITE-DIFFERENCE SOLVERS (lane w1187, 2026-12-30; docs/families/pde.md "Gradients in the coefficients"):
the steps of heat, advection and wave whose coefficient varies over the grid, and the transpose of each step (its discrete
adjoint), written ONCE for the device (pde/device/pde_adjoint.mojo, pde/device/pde_device.mojo) and the host
(pde/host/pde_adjoint_host.mojo, pde/host/pde_host.mojo). A step of a constant coefficient stays pde/pde_body.mojo's.

THE RATE of axis a at point i is the one number a scheme multiplies a difference by there:
  heat       r_a(i) = D dt / dx_a^2 k(i)              a face between i and j carries (r_a(i) + r_a(j)) / 2 (u_j - u_i): the
                                                      divergence of k grad u, which keeps the total of u
  advection  c_a(i) = v_a dt / dx_a k_a(i)            the upwind side by the sign of c_a(i)
  wave       s_a(i) = (c dt / dx_a)^2 k(i)^2          (c k)^2 times the second difference
k is the caller's coefficient field, or 1 everywhere (`varied` False: a compile-time word, so a constant coefficient reads none).

THE TRANSPOSE. A step makes u' from u, row by row; with L the later loss's gradient in u' (`lam`), a pull makes the gradient in u and
adds the gradient in the rates into `rate` (one plane of the grid an axis):
  lam_j <- sum over the rows i that read u_j of (their weight on u_j) lam_i          rate_a(j) += the d(row) / d(rate_a(j)) lam_row
Written as a GATHER: point j asks each neighbour i whether i's row reads it, so every point is written by one thread and the
additions have one order (the point's own row, then along each axis in axis order the side before it, then the side after).
Under the mirrored boundary an end's row reads its one neighbour TWICE (`ends`), which is all that boundary changes. Under a
held boundary the edge rows are the constant g: `pde_edge_take_point` moves their gradient into g's before a pull, so a pull
meets zeros there and tests nothing.
WITH A CONSTANT COEFFICIENT the transpose of a step is a step (pde/rules_linear_steps.mojo THE GRID), and a pull is written with
the step's own operations in the step's own order, on the values the readers hold (`pde_read_back`, `pde_second_back`): the
explicit heat, upwind and Lax-Wendroff pulls make the words that rule makes by the function run again. So the gradient in u0
does not move when a coefficient's is asked beside it. (The implicit 'cg' step is that solve itself. The sweeps' transpose and the
leapfrog's add the same terms in another order than the function run again: those two agree to rounding.)
Every product is the pinned one and every sum is flushed, as pde/pde_body.mojo's module note says of its own.

A FIELD'S VALUES are refused where they are NaN, infinite or (a diffusivity's, a speed's) below 0: the first step's launch, which
reads them all, leaves the word (`pde_coefficient_look`), and the run reads it once, at its end. A backward may run no forward
step at all, so it looks before its first pull.

THE WORD W (pde/pde_body.mojo): the steps with a coefficient field are over it; the transposes are float32's."""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul, identical_div
from core.width_words import uge, uminus, unum, uover, uplus, utimes
from pde.pde_body import (
    PdePtr, PdeWords, PDE_BC_PERIODIC, PDE_BC_DIRICHLET, PDE_BC_NEUMANN, pde_coord, pde_extent, pde_stride, pde_pick, pde_neighbor,
    pde_on_edge, pde_second_diff, pde_weight,
)


@fieldwise_init
struct PdeGrid(ImplicitlyCopyable, Movable):
    """The grid and its boundary as the bodies below read them (pde/pde_body.mojo THE GRID, THE BOUNDARIES)."""
    var n0: Int
    var n1: Int
    var n2: Int
    var first: Int
    var bc: Int

    @always_inline
    def size(self) -> Int:
        return self.n0 * self.n1 * self.n2

    @always_inline
    def neighbor(self, i: Int, axis: Int, d: Int) -> Int:
        """The point element i's row reads at offset d along `axis`."""
        return pde_neighbor(i, axis, d, self.n0, self.n1, self.n2, self.bc)

    @always_inline
    def reader(self, j: Int, axis: Int, d: Int) -> Int:
        """The point beside j at offset d along `axis`, whose row reads j; -1 past an end that does not wrap."""
        var c = pde_coord(j, self.n1, self.n2, axis)
        var n = pde_extent(self.n0, self.n1, self.n2, axis)
        var i = c + d
        if i < 0 or i >= n:
            if self.bc != PDE_BC_PERIODIC:
                return -1
            i = n - 1 if i < 0 else 0
        return j + (i - c) * pde_stride(self.n1, self.n2, axis)

    @always_inline
    def ends(self, i: Int, axis: Int) -> Bool:
        """Element i's row reads one neighbour along `axis` twice: an end under the mirrored boundary."""
        if self.bc != PDE_BC_NEUMANN:
            return False
        var c = pde_coord(i, self.n1, self.n2, axis)
        return c == 0 or c == pde_extent(self.n0, self.n1, self.n2, axis) - 1

    @always_inline
    def held(self, i: Int) -> Bool:
        """Element i's row is the boundary's value."""
        return self.bc == PDE_BC_DIRICHLET and pde_on_edge(i, self.n0, self.n1, self.n2, self.first)


@always_inline
def pde_rate[W: DType, //, varied: Bool](k: PdeWords[W], i: Int, axis: Int, first: Int, plane: Int, r0: Scalar[W], r1: Scalar[W],
                                         r2: Scalar[W]) -> Scalar[W]:
    """The rate of `axis` at i: the axis's number, times the coefficient there (`plane`: `PdeRequest.plane`)."""
    comptime if varied:
        return utimes(pde_pick(axis, r0, r1, r2), k[unsafe_offset=(axis - first) * plane + i])
    else:
        return pde_pick(axis, r0, r1, r2)


@always_inline
def pde_rate_squared[W: DType, //, varied: Bool](k: PdeWords[W], i: Int, axis: Int, s0: Scalar[W], s1: Scalar[W],
                                                 s2: Scalar[W]) -> Scalar[W]:
    """The wave's rate of `axis` at i: the axis's number times the coefficient's square."""
    comptime if varied:
        var c = k[unsafe_offset=i]
        return utimes(utimes(pde_pick(axis, s0, s1, s2), c), c)
    else:
        return pde_pick(axis, s0, s1, s2)


@always_inline
def pde_rate_add(rate: PdePtr, at: Int, value: Float32):
    rate[unsafe_offset=at] = ftz(rate[unsafe_offset=at] + value)


@always_inline
def pde_coefficient_look[W: DType, //](k: PdeWords[W], mark: PdeWords[W], i: Int, planes: Int, plane: Int, signed: Bool):
    """`mark` becomes 1 where a value of the field at point i is NaN, infinite or, unless `signed`, below 0. Only 1 is ever
    stored, so the points' order does not matter; the test is on the bits (Metal flushes what it compares)."""
    for p in range(planes):  # small-loop: the field's planes, at most three
        comptime if W == DType.uint64:
            var wide = rebind[UInt64](k[unsafe_offset=p * plane + i])
            if (wide & UInt64(0x7FFFFFFFFFFFFFFF)) >= UInt64(0x7FF0000000000000) or (not signed and wide > UInt64(0x8000000000000000)):
                mark[unsafe_offset=0] = unum[W, 1.0]()
        else:
            var word = bitcast[DType.uint32](rebind[Float32](k[unsafe_offset=p * plane + i]))
            if (word & UInt32(0x7FFFFFFF)) >= UInt32(0x7F800000) or (not signed and word > UInt32(0x80000000)):
                mark[unsafe_offset=0] = unum[W, 1.0]()


# ---------------------------------------------------------------- the steps with a coefficient field


@always_inline
def pde_heat_varied_point[W: DType, //](src: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], i: Int, gr: PdeGrid, g: Scalar[W],
                                        h0: Scalar[W], h1: Scalar[W], h2: Scalar[W]):
    """One forward-Euler step of u_t = D div(k grad u) at i: u + (h(j) + h(i)) (u_j - u) for the side before, then after, along
    each axis in axis order; h is half the rate."""
    if gr.held(i):
        dst[unsafe_offset=i] = g
        return
    var u = src[unsafe_offset=i]
    var acc = u
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        var h = pde_rate[True](k, i, a, gr.first, 0, h0, h1, h2)
        for d in range(-1, 2, 2):  # small-loop: the two sides
            var j = gr.neighbor(i, a, d)
            var w = uplus(pde_rate[True](k, j, a, gr.first, 0, h0, h1, h2), h)
            acc = uplus(acc, utimes(w, uminus(src[unsafe_offset=j], u)))
    dst[unsafe_offset=i] = acc


@always_inline
def pde_varied_operator[W: DType, //](x: PdeWords[W], k: PdeWords[W], i: Int, gr: PdeGrid, h0: Scalar[W], h1: Scalar[W],
                                      h2: Scalar[W]) -> Scalar[W]:
    """(A x)_i of the backward-Euler operator with a coefficient field: x_i minus the explicit step's sum of faces."""
    var u = x[unsafe_offset=i]
    var acc = u
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        var h = pde_rate[True](k, i, a, gr.first, 0, h0, h1, h2)
        for d in range(-1, 2, 2):  # small-loop: the two sides
            var j = gr.neighbor(i, a, d)
            var w = uplus(pde_rate[True](k, j, a, gr.first, 0, h0, h1, h2), h)
            acc = uminus(acc, utimes(w, uminus(x[unsafe_offset=j], u)))
    return acc


@always_inline
def pde_varied_residual_point[W: DType, //](b: PdeWords[W], x: PdeWords[W], k: PdeWords[W], r: PdeWords[W], p: PdeWords[W], i: Int,
                                            gr: PdeGrid, h0: Scalar[W], h1: Scalar[W], h2: Scalar[W]):
    """`pde_cg_residual_point` of the operator with a coefficient field."""
    var v = unum[W, 0.0]()
    if not gr.held(i):
        v = uminus(b[unsafe_offset=i], pde_varied_operator(x, k, i, gr, h0, h1, h2))
    r[unsafe_offset=i] = v
    p[unsafe_offset=i] = v


@always_inline
def pde_varied_product_point[W: DType, //](p: PdeWords[W], k: PdeWords[W], q: PdeWords[W], i: Int, gr: PdeGrid, h0: Scalar[W],
                                           h1: Scalar[W], h2: Scalar[W]):
    """`pde_cg_product_point` of the operator with a coefficient field."""
    var v = unum[W, 0.0]()
    if not gr.held(i):
        v = pde_varied_operator(p, k, i, gr, h0, h1, h2)
    q[unsafe_offset=i] = v


@always_inline
def pde_varied_jacobi_point[W: DType, //](b: PdeWords[W], x: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], i: Int, gr: PdeGrid,
                                          g: Scalar[W], h0: Scalar[W], h1: Scalar[W], h2: Scalar[W]):
    """One Jacobi sweep with a coefficient field: (b_i + the faces' weights times their neighbours) / (1 + the weights)."""
    if gr.held(i):
        dst[unsafe_offset=i] = g
        return
    var acc = b[unsafe_offset=i]
    var diag = unum[W, 1.0]()
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        var h = pde_rate[True](k, i, a, gr.first, 0, h0, h1, h2)
        for d in range(-1, 2, 2):  # small-loop: the two sides
            var j = gr.neighbor(i, a, d)
            var w = uplus(pde_rate[True](k, j, a, gr.first, 0, h0, h1, h2), h)
            acc = uplus(acc, utimes(w, x[unsafe_offset=j]))
            diag = uplus(diag, w)
    dst[unsafe_offset=i] = uover(acc, diag)


@always_inline
def pde_upwind_varied_point[W: DType, //](src: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], i: Int, gr: PdeGrid, g: Scalar[W],
                                          plane: Int, nu0: Scalar[W], nu1: Scalar[W], nu2: Scalar[W]):
    """`pde_upwind_point` with the rate of each axis at i."""
    if gr.held(i):
        dst[unsafe_offset=i] = g
        return
    var u = src[unsafe_offset=i]
    var acc = u
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        var c = pde_rate[True](k, i, a, gr.first, plane, nu0, nu1, nu2)
        var d: Scalar[W]
        if uge(c, unum[W, 0.0]()):
            d = uminus(u, src[unsafe_offset=gr.neighbor(i, a, -1)])
        else:
            d = uminus(src[unsafe_offset=gr.neighbor(i, a, 1)], u)
        acc = uminus(acc, utimes(c, d))
    dst[unsafe_offset=i] = acc


@always_inline
def pde_wave_varied_start_point[W: DType, //](src: PdeWords[W], vel: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], i: Int,
                                              gr: PdeGrid, g: Scalar[W], dt: Scalar[W], hs0: Scalar[W], hs1: Scalar[W],
                                              hs2: Scalar[W]):
    """`pde_wave_start_point` with the rate at i (hs: half of it)."""
    if gr.held(i):
        dst[unsafe_offset=i] = g
        return
    var u = src[unsafe_offset=i]
    var acc = uplus(u, utimes(dt, vel[unsafe_offset=i]))
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        var s = pde_rate_squared[True](k, i, a, hs0, hs1, hs2)
        acc = uplus(acc, utimes(s, pde_second_diff(src, i, u, a, gr.n0, gr.n1, gr.n2, gr.bc)))
    dst[unsafe_offset=i] = acc


@always_inline
def pde_leapfrog_varied_point[W: DType, //](prev: PdeWords[W], cur: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], i: Int,
                                            gr: PdeGrid, g: Scalar[W], s0: Scalar[W], s1: Scalar[W], s2: Scalar[W]):
    """`pde_leapfrog_point` with the rate at i."""
    if gr.held(i):
        dst[unsafe_offset=i] = g
        return
    var u = cur[unsafe_offset=i]
    var acc = uminus(uplus(u, u), prev[unsafe_offset=i])
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        var s = pde_rate_squared[True](k, i, a, s0, s1, s2)
        acc = uplus(acc, utimes(s, pde_second_diff(cur, i, u, a, gr.n0, gr.n1, gr.n2, gr.bc)))
    dst[unsafe_offset=i] = acc


# ---------------------------------------------------------------- the transposes


@always_inline
def pde_edge_take_point(lam: PdePtr, taken: PdePtr, j: Int, gr: PdeGrid):
    """The gradient of a held edge row is the boundary value's: added into `taken` there, and 0 left behind."""
    if gr.held(j):
        taken[unsafe_offset=j] = ftz(taken[unsafe_offset=j] + lam[unsafe_offset=j])
        lam[unsafe_offset=j] = Float32(0)


@always_inline
def pde_read_back(lam: PdePtr, j: Int, axis: Int, d: Int, gr: PdeGrid) -> Float32:
    """What the neighbours' sum of the row beside j (offset d along `axis`) hands to j: its gradient, twice where it reads j twice,
    0 where there is no such row."""
    var i = gr.reader(j, axis, d)
    if i < 0:
        return Float32(0)
    var li = lam[unsafe_offset=i]
    if gr.ends(i, axis):
        return ftz(li + li)
    return li


@always_inline
def pde_second_back(lam: PdePtr, j: Int, lj: Float32, axis: Int, gr: PdeGrid) -> Float32:
    """The transpose of `pde_second_diff`, in its order: (left + right) - (lj + lj)."""
    var both = ftz(pde_read_back(lam, j, axis, -1, gr) + pde_read_back(lam, j, axis, 1, gr))
    return ftz(both - ftz(lj + lj))


@always_inline
def pde_slope_back(lam: PdePtr, j: Int, axis: Int, d: Int, gr: PdeGrid) -> Float32:
    """The gradient of the row beside j, 0 where there is none or where its central difference is 0 (a mirrored end)."""
    var i = gr.reader(j, axis, d)
    if i < 0 or gr.ends(i, axis):
        return Float32(0)
    return lam[unsafe_offset=i]


@always_inline
def pde_corner_back(lam: PdePtr, j: Int, a: Int, da: Int, b: Int, db: Int, gr: PdeGrid) -> Float32:
    """`pde_slope_back` along two axes: the row at offsets da along a and db along b."""
    var i = gr.reader(j, a, da)
    if i < 0 or gr.ends(i, a):
        return Float32(0)
    return pde_slope_back(lam, i, b, db, gr)


@always_inline
def pde_weigh_point(v: PdePtr, dst: PdePtr, j: Int, gr: PdeGrid, inverse: Bool):
    """v times the trapezoid's weight W, or its inverse (both exact powers of two): the mirrored operator A is symmetric in W,
    so its transpose's solve is W A^-1 W^-1."""
    var w = pde_weight(j, gr.n0, gr.n1, gr.n2, gr.first, gr.bc)
    if inverse:
        w = identical_div(Float32(1), w)
    dst[unsafe_offset=j] = ftz(identical_mul(v[unsafe_offset=j], w))


@always_inline
def pde_heat_pull_point[varied: Bool](u: PdePtr, k: PdePtr, lam: PdePtr, dst: PdePtr, rate: PdePtr, j: Int, gr: PdeGrid,
                                      h0: Float32, h1: Float32, h2: Float32):
    """The transpose of the sum of faces I + L at u: the explicit step's; and, with lam the implicit step's solved adjoint and u
    its answer, the rates' gradient of that step (dst at the edges is then what the held value gets through its neighbours).
    d(row) / d(rate_a(j)) is half of (u_i - u_j) (lam_j - lam_i) a face."""
    var lj = lam[unsafe_offset=j]
    var uj = u[unsafe_offset=j]
    var acc = lj
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        var h = pde_rate[varied](k, j, a, gr.first, 0, h0, h1, h2)
        var grown = Float32(0)
        comptime if not varied:  # (the step's own operations: h + h is its rate, exactly)
            acc = ftz(acc + ftz(identical_mul(ftz(h + h), pde_second_back(lam, j, lj, a, gr))))
        for d in range(-1, 2, 2):  # small-loop: the two sides
            var near = gr.neighbor(j, a, d)  # j's own row reads it
            comptime if varied:
                var w = ftz(pde_rate[True](k, near, a, gr.first, 0, h0, h1, h2) + h)
                acc = ftz(acc - ftz(identical_mul(w, lj)))
            grown = ftz(grown + ftz(identical_mul(lj, ftz(u[unsafe_offset=near] - uj))))
            var i = gr.reader(j, a, d)       # and i's row reads j
            if i >= 0:
                var li = lam[unsafe_offset=i]
                if gr.ends(i, a):
                    li = ftz(li + li)
                comptime if varied:
                    var back = ftz(pde_rate[True](k, i, a, gr.first, 0, h0, h1, h2) + h)
                    acc = ftz(acc + ftz(identical_mul(back, li)))
                grown = ftz(grown + ftz(identical_mul(li, ftz(uj - u[unsafe_offset=i]))))
        pde_rate_add(rate, (a - gr.first) * gr.size() + j, ftz(identical_mul(Float32(0.5), grown)))
    dst[unsafe_offset=j] = acc


@always_inline
def pde_jacobi_share_point[varied: Bool](mu: PdePtr, k: PdePtr, share: PdePtr, kept: PdePtr, j: Int, gr: PdeGrid,
                                         inv_diag: Float32, h0: Float32, h1: Float32, h2: Float32):
    """A sweep's gradient over the row's diagonal, which is what the right-hand side gets: into `share`, and added to `kept`."""
    var t: Float32
    comptime if varied:
        var diag = Float32(1)
        for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
            var h = pde_rate[True](k, j, a, gr.first, 0, h0, h1, h2)
            for d in range(-1, 2, 2):  # small-loop: the two sides
                diag = ftz(diag + ftz(pde_rate[True](k, gr.neighbor(j, a, d), a, gr.first, 0, h0, h1, h2) + h))
        t = identical_div(mu[unsafe_offset=j], diag)
    else:
        t = ftz(identical_mul(mu[unsafe_offset=j], inv_diag))
    share[unsafe_offset=j] = t
    kept[unsafe_offset=j] = ftz(kept[unsafe_offset=j] + t)


@always_inline
def pde_jacobi_pull_point[varied: Bool](x: PdePtr, y: PdePtr, k: PdePtr, share: PdePtr, dst: PdePtr, rate: PdePtr, j: Int,
                                        gr: PdeGrid, h0: Float32, h1: Float32, h2: Float32):
    """The transpose of the sweep y = (b + faces x) / diag in x, from `share`; the rates' gradient of a face is half of
    share (x of the neighbour - y of the row)."""
    var tj = share[unsafe_offset=j]
    var xj = x[unsafe_offset=j]
    var yj = y[unsafe_offset=j]
    var acc = Float32(0)
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        var h = pde_rate[varied](k, j, a, gr.first, 0, h0, h1, h2)
        var grown = Float32(0)
        for d in range(-1, 2, 2):  # small-loop: the two sides
            grown = ftz(grown + ftz(identical_mul(tj, ftz(x[unsafe_offset=gr.neighbor(j, a, d)] - yj))))
            var i = gr.reader(j, a, d)
            if i >= 0:
                var ti = share[unsafe_offset=i]
                if gr.ends(i, a):
                    ti = ftz(ti + ti)
                var back = ftz(pde_rate[varied](k, i, a, gr.first, 0, h0, h1, h2) + h)
                acc = ftz(acc + ftz(identical_mul(back, ti)))
                grown = ftz(grown + ftz(identical_mul(ti, ftz(xj - y[unsafe_offset=i]))))
        pde_rate_add(rate, (a - gr.first) * gr.size() + j, ftz(identical_mul(Float32(0.5), grown)))
    dst[unsafe_offset=j] = acc


@always_inline
def pde_sum_point(a: PdePtr, dst: PdePtr, j: Int):
    """dst += a."""
    dst[unsafe_offset=j] = ftz(dst[unsafe_offset=j] + a[unsafe_offset=j])


@always_inline
def pde_upwind_pull_point[varied: Bool](u: PdePtr, k: PdePtr, lam: PdePtr, dst: PdePtr, rate: PdePtr, j: Int, gr: PdeGrid,
                                        plane: Int, nu0: Float32, nu1: Float32, nu2: Float32):
    """The transpose of the upwind step at u. A row reads its neighbour before it where its rate is >= 0 and the one after it
    elsewhere, with the rate's size for a weight (at a rate of 0 the slope is the >= 0 side's, the branch the step takes)."""
    var lj = lam[unsafe_offset=j]
    var uj = u[unsafe_offset=j]
    var acc = lj
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        var c = pde_rate[varied](k, j, a, gr.first, plane, nu0, nu1, nu2)
        var slope: Float32
        if c >= Float32(0):
            slope = ftz(uj - u[unsafe_offset=gr.neighbor(j, a, -1)])
        else:
            slope = ftz(u[unsafe_offset=gr.neighbor(j, a, 1)] - uj)
        pde_rate_add(rate, (a - gr.first) * gr.size() + j, -ftz(identical_mul(lj, slope)))
        comptime if varied:
            acc = ftz(acc - ftz(identical_mul(abs(c), lj)))
        # the row after j reads it as the one before; a mirrored end reads its one neighbour on either side
        var told = Float32(0)
        for d in range(-1, 2, 2):  # small-loop: the two sides
            var i = gr.reader(j, a, d)
            if i < 0:
                continue
            var ci = pde_rate[varied](k, i, a, gr.first, plane, nu0, nu1, nu2)
            if gr.ends(i, a) or (ci >= Float32(0)) == (d == 1):
                comptime if varied:
                    acc = ftz(acc + ftz(identical_mul(abs(ci), lam[unsafe_offset=i])))
                else:
                    told = ftz(told + lam[unsafe_offset=i])
        comptime if not varied:  # (the step of velocity -c, in its own operations)
            acc = ftz(acc + ftz(identical_mul(abs(c), ftz(told - lj))))
    dst[unsafe_offset=j] = acc


@always_inline
def pde_lax_wendroff_pull_point(u: PdePtr, lam: PdePtr, dst: PdePtr, rate: PdePtr, j: Int, gr: PdeGrid, nu0: Float32,
                                nu1: Float32, nu2: Float32, h0: Float32, h1: Float32, h2: Float32, q0: Float32, q1: Float32,
                                q2: Float32, k01: Float32, k02: Float32, k12: Float32):
    """The transpose of the Lax-Wendroff step at u: the central difference's rows read j with +1 from before and -1 from after (a
    mirrored end reads its one neighbour with both, 0), the second difference's as the heat step's, and a cross term is the
    central difference of two axes one after the other. d(row) / d(nu_a) = -(central_a u) / 2 + nu_a (second_a u) + the sum
    over the other axes b of nu_b / 4 (central_a central_b u)."""
    var lj = lam[unsafe_offset=j]
    var uj = u[unsafe_offset=j]
    var acc = lj
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        # (the step of velocity -c, in its own operations: the first difference changes its sign, the second does not)
        var tilt = ftz(pde_slope_back(lam, j, a, 1, gr) - pde_slope_back(lam, j, a, -1, gr))
        acc = ftz(acc + ftz(identical_mul(pde_pick(a, h0, h1, h2), tilt)))
        acc = ftz(acc + ftz(identical_mul(pde_pick(a, q0, q1, q2), pde_second_back(lam, j, lj, a, gr))))
        var before = gr.neighbor(j, a, -1)
        var after = gr.neighbor(j, a, 1)
        var ul = u[unsafe_offset=before]
        var ur = u[unsafe_offset=after]
        var slope = -ftz(identical_mul(Float32(0.5), ftz(ur - ul)))
        slope = ftz(slope + ftz(identical_mul(pde_pick(a, nu0, nu1, nu2), ftz(ftz(ul + ur) - ftz(uj + uj)))))
        for b in range(gr.first, 3):  # small-loop: the other axes
            if b == a:
                continue
            var cross = ftz(ftz(u[unsafe_offset=gr.neighbor(after, b, 1)] - u[unsafe_offset=gr.neighbor(after, b, -1)])
                            - ftz(u[unsafe_offset=gr.neighbor(before, b, 1)] - u[unsafe_offset=gr.neighbor(before, b, -1)]))
            var quarter = ftz(identical_mul(Float32(0.25), pde_pick(b, nu0, nu1, nu2)))
            slope = ftz(slope + ftz(identical_mul(quarter, cross)))
        pde_rate_add(rate, (a - gr.first) * gr.size() + j, ftz(identical_mul(lj, slope)))
    for a in range(gr.first, 3):  # small-loop: the axis pairs a < b, in order
        for b in range(a + 1, 3):  # small-loop: the second axis of the pair
            var weight = k01 if (a == 0 and b == 1) else (k02 if a == 0 else k12)
            var ahead = ftz(pde_corner_back(lam, j, a, 1, b, 1, gr) - pde_corner_back(lam, j, a, 1, b, -1, gr))
            var behind = ftz(pde_corner_back(lam, j, a, -1, b, 1, gr) - pde_corner_back(lam, j, a, -1, b, -1, gr))
            acc = ftz(acc + ftz(identical_mul(weight, ftz(ahead - behind))))
    dst[unsafe_offset=j] = acc


@always_inline
def pde_wave_pull_point[varied: Bool, start: Bool](u: PdePtr, k: PdePtr, lam: PdePtr, old: PdePtr, dst: PdePtr, rate: PdePtr,
                                                   j: Int, gr: PdeGrid, s0: Float32, s1: Float32, s2: Float32):
    """The transpose of the leapfrog step from u_n = u: with lam the gradient in u_(n+1) and `old` the one in u_(n+2) (0 past the
    end), the gradient in u_n is 2 lam - old + the second differences' transpose of (rate lam). `start`: the first step, whose
    u_1 = u_0 + dt v + half the second differences: lam once, and s the halves."""
    var lj = lam[unsafe_offset=j]
    var uj = u[unsafe_offset=j]
    var acc: Float32
    comptime if start:
        acc = ftz(lj - old[unsafe_offset=j])
    else:
        acc = ftz(ftz(lj + lj) - old[unsafe_offset=j])
    for a in range(gr.first, 3):  # small-loop: the active axes, in axis order
        comptime if varied:
            var sj = ftz(identical_mul(pde_rate_squared[True](k, j, a, s0, s1, s2), lj))
            acc = ftz(acc - ftz(sj + sj))
            for d in range(-1, 2, 2):  # small-loop: the two sides
                var i = gr.reader(j, a, d)
                if i < 0:
                    continue
                var si = ftz(identical_mul(pde_rate_squared[True](k, i, a, s0, s1, s2), lam[unsafe_offset=i]))
                if gr.ends(i, a):
                    si = ftz(si + si)
                acc = ftz(acc + si)
        else:  # (the leapfrog's own operations)
            acc = ftz(acc + ftz(identical_mul(pde_pick(a, s0, s1, s2), pde_second_back(lam, j, lj, a, gr))))
        var grown = ftz(identical_mul(lj, pde_second_diff(u, j, uj, a, gr.n0, gr.n1, gr.n2, gr.bc)))
        comptime if start:
            grown = ftz(identical_mul(Float32(0.5), grown))
        pde_rate_add(rate, (a - gr.first) * gr.size() + j, grown)
    dst[unsafe_offset=j] = acc


@always_inline
def pde_scale_point(src: PdePtr, dst: PdePtr, j: Int, factor: Float32):
    """dst = factor src: the initial velocity's gradient, dt times the first step's."""
    dst[unsafe_offset=j] = ftz(identical_mul(factor, src[unsafe_offset=j]))
