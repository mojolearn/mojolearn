# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The arithmetic of the PDE family (`mojolearn.pde`, lane nf-pde, 2026-12-01), written ONCE and called by the
device kernels (pde/device/pde_device.mojo) and the host column (pde/host/pde_host.mojo), so the two agree bit for
bit (AGENTS.md "One body per operation"). No GPU import: the host binding compiles this file.

THE GRID. Every field is a C-order float32 array of rank 1, 2 or 3, read as the 3-D grid (n0, n1, n2) with leading
axes of one: rank r has its active axes `first` = 3 - r .. 2. Element i has coordinates
i0 = i // (n1 n2), i1 = (i // n2) % n1, i2 = i % n2. Every loop over axes runs a = first, first + 1, .., 2 (the
slowest axis first): that is THE axis order of every sum below.

THE BOUNDARIES (one code for every face of the grid):
  PDE_BC_PERIODIC   the neighbour of coordinate 0 at -1 is n - 1, of n - 1 at +1 is 0;
  PDE_BC_DIRICHLET  the nodes with any active coordinate 0 or n - 1 hold the boundary value g every step (they are
                    never updated); an interior node's neighbours are always inside the grid;
  PDE_BC_NEUMANN    zero normal derivative by the mirrored ghost node: the neighbour of 0 at -1 is node 1, of
                    n - 1 at +1 is node n - 2 (second order at the boundary node).

THE HAZARD ROWS OF THIS FAMILY (what is pinned; docs/families/pde.md has the table):
  1. Every product that feeds a sum is the pinned multiply (`identical_mul`: no fused multiply-add on any vendor or
     on the host), every sum and product is flushed (`ftz`), and every stencil sum is written in ONE order, stated
     at its body: (left + right) - (u + u) for a second difference, then the axes in axis order.
  2. Every reduction (the conjugate-gradient dot products, the shallow-water wave-speed maximum) is the fixed tree
     of `pde_tree_combine` over blocks of PDE_RB = 256 words, zero padded: block k holds words 256 k .. 256 k + 255,
     its pairs combine at strides 128, 64, .., 1 (word t with word t + stride), then the block results are reduced
     again the same way until one word is left. The shape depends only on the word count, never on a thread or
     task count; the device runs it in shared memory, the host in a local block, the same pairs in the same order.
  3. Decisions made on floating words: the conjugate-gradient ratio (`pde_cg_ratio`: a denominator that is not
     > 0, or a zero numerator, gives 0, so a converged or broken-down iteration leaves x unchanged); the upwind
     direction (decided on the sign of the Courant number, an INPUT word, never a computed one: a zero velocity
     takes the >= 0 branch, whose term is then zero); the shallow-water dry cell (`pde_sw_vel`: a depth that is not
     > 0 has velocity 0, and the wave speed reads max(h, 0)); the shallow-water face speed and the adaptive step's
     speed maximum (`portable_fmaxf`, the total order of the words, so the result does not depend on argument or
     fold order); the spectral zero mode (|k|^2 == 0 gives 0: the mean-free Poisson solution) and the dealiasing
     mask (|m| > n // 3 is zeroed, an integer test).
  4. `exp`, `sqrt` and division are the portable correctly-rounded or one-arithmetic forms (`identical_exp`,
     `identical_sqrt`, `identical_div`), never a vendor's.
"""
from checks.numerics import ftz, identical_mul, identical_div, identical_sqrt, identical_exp, portable_fmaxf

#: One float32 word of a field, a work buffer or a scalar block: the same type on the device kernels and the host.
comptime PdePtr = MutPointer[Float32, MutAnyOrigin]

comptime PDE_BC_PERIODIC = 0
comptime PDE_BC_DIRICHLET = 1
comptime PDE_BC_NEUMANN = 2

#: The shallow-water ghost-cell rules (Clawpack's boundary names): periodic, wall (the normal momentum of the
#: mirrored cell negated), extrap (zero-order extrapolation: the ghost is the boundary cell).
comptime PDE_SW_PERIODIC = 0
comptime PDE_SW_WALL = 1
comptime PDE_SW_EXTRAP = 2

#: The width of every reduction block (hazard row 2). A power of two; the device launches PDE_RB threads a block.
comptime PDE_RB = 256

#: What a reduction combines: a sum (dot products) or a maximum (wave speeds).
comptime PDE_RED_SUM = 0
comptime PDE_RED_MAX = 1


# ---------------------------------------------------------------- the grid


@always_inline
def pde_coord(i: Int, n1: Int, n2: Int, axis: Int) -> Int:
    """The coordinate of element i along `axis` (0, 1 or 2) of the (n0, n1, n2) grid."""
    if axis == 2:
        return i % n2
    if axis == 1:
        return (i // n2) % n1
    return i // (n1 * n2)


@always_inline
def pde_extent(n0: Int, n1: Int, n2: Int, axis: Int) -> Int:
    if axis == 2:
        return n2
    if axis == 1:
        return n1
    return n0


@always_inline
def pde_stride(n1: Int, n2: Int, axis: Int) -> Int:
    if axis == 2:
        return 1
    if axis == 1:
        return n2
    return n1 * n2


@always_inline
def pde_pick(axis: Int, c0: Float32, c1: Float32, c2: Float32) -> Float32:
    """The per-axis coefficient of `axis`."""
    if axis == 2:
        return c2
    if axis == 1:
        return c1
    return c0


@always_inline
def pde_shift(i: Int, c: Int, n: Int, stride: Int, d: Int, bc: Int) -> Int:
    """The element at offset d (-1 or +1) along an axis on which element i has coordinate c of n (step `stride`),
    under the boundary code `bc` (module docstring). A Dirichlet interior node never reaches past the grid; the
    mirrored rule is used there too, so the index is always inside the array."""
    var j = c + d
    if j < 0:
        j = n - 1 if bc == PDE_BC_PERIODIC else 1
    elif j >= n:
        j = 0 if bc == PDE_BC_PERIODIC else n - 2
    return i + (j - c) * stride


@always_inline
def pde_on_edge(i: Int, n0: Int, n1: Int, n2: Int, first: Int) -> Bool:
    """True when any active coordinate of element i is 0 or its extent - 1 (a Dirichlet node)."""
    for a in range(first, 3):  # small-loop: the active axes
        var c = pde_coord(i, n1, n2, a)
        if c == 0 or c == pde_extent(n0, n1, n2, a) - 1:
            return True
    return False


@always_inline
def pde_weight(i: Int, n0: Int, n1: Int, n2: Int, first: Int, bc: Int) -> Float32:
    """The trapezoid weight of element i in the conjugate-gradient inner product: under PDE_BC_NEUMANN one half per
    active axis on which the element is a boundary node (1, 0.5, 0.25 or 0.125, exact), else 1. The mirrored
    operator is self-adjoint in this inner product (docs/families/pde.md), so conjugate gradients apply."""
    if bc != PDE_BC_NEUMANN:
        return Float32(1)
    var w = Float32(1)
    for a in range(first, 3):  # small-loop: the active axes
        var c = pde_coord(i, n1, n2, a)
        if c == 0 or c == pde_extent(n0, n1, n2, a) - 1:
            w = w * Float32(0.5)  # exact: a power of two times a power of two
    return w


@always_inline
def pde_second_diff(src: PdePtr, i: Int, u: Float32, axis: Int, n0: Int, n1: Int, n2: Int, bc: Int) -> Float32:
    """(left + right) - (u + u) along `axis`, each sum flushed, in this order."""
    var c = pde_coord(i, n1, n2, axis)
    var n = pde_extent(n0, n1, n2, axis)
    var s = pde_stride(n1, n2, axis)
    var ul = src[unsafe_offset=pde_shift(i, c, n, s, -1, bc)]
    var ur = src[unsafe_offset=pde_shift(i, c, n, s, 1, bc)]
    return ftz(ftz(ul + ur) - ftz(u + u))


@always_inline
def pde_neighbor_sum(src: PdePtr, i: Int, axis: Int, n0: Int, n1: Int, n2: Int, bc: Int) -> Float32:
    """left + right along `axis`, flushed."""
    var c = pde_coord(i, n1, n2, axis)
    var n = pde_extent(n0, n1, n2, axis)
    var s = pde_stride(n1, n2, axis)
    return ftz(src[unsafe_offset=pde_shift(i, c, n, s, -1, bc)] + src[unsafe_offset=pde_shift(i, c, n, s, 1, bc)])


@always_inline
def pde_neighbor(i: Int, axis: Int, d: Int, n0: Int, n1: Int, n2: Int, bc: Int) -> Int:
    """The index of element i's neighbour at offset d along `axis`."""
    var c = pde_coord(i, n1, n2, axis)
    return pde_shift(i, c, pde_extent(n0, n1, n2, axis), pde_stride(n1, n2, axis), d, bc)


# ---------------------------------------------------------------- the heat equation


@always_inline
def pde_heat_point(src: PdePtr, dst: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, bc: Int, g: Float32,
                   r0: Float32, r1: Float32, r2: Float32):
    """One forward-Euler (FTCS) step of u_t = D lap u at element i: u + r_a ((left + right) - (u + u)) for the
    active axes in axis order, r_a = D dt / dx_a^2; a Dirichlet node is set to g."""
    if bc == PDE_BC_DIRICHLET and pde_on_edge(i, n0, n1, n2, first):
        dst[unsafe_offset=i] = g
        return
    var u = src[unsafe_offset=i]
    var acc = u
    for a in range(first, 3):  # small-loop: the active axes, in axis order
        var lap = pde_second_diff(src, i, u, a, n0, n1, n2, bc)
        acc = ftz(acc + ftz(identical_mul(pde_pick(a, r0, r1, r2), lap)))
    dst[unsafe_offset=i] = acc


@always_inline
def pde_operator_value(x: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, bc: Int, diag: Float32,
                       r0: Float32, r1: Float32, r2: Float32) -> Float32:
    """(A x)_i for the backward-Euler operator A = (1 + 2 sum r_a) I - sum r_a (left + right): diag x_i first,
    then minus r_a (left + right) for the active axes in axis order. THE one body of A: the conjugate-gradient
    product and the initial residual both call it."""
    var acc = ftz(identical_mul(diag, x[unsafe_offset=i]))
    for a in range(first, 3):  # small-loop: the active axes, in axis order
        var nb = pde_neighbor_sum(x, i, a, n0, n1, n2, bc)
        acc = ftz(acc - ftz(identical_mul(pde_pick(a, r0, r1, r2), nb)))
    return acc


@always_inline
def pde_jacobi_point(b: PdePtr, x: PdePtr, dst: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, bc: Int,
                     g: Float32, inv_diag: Float32, r0: Float32, r1: Float32, r2: Float32):
    """One Jacobi sweep of A x = b at element i: (b_i + r_a (left + right) for the active axes in axis order)
    times 1 / diag (the word made once on the host, `pde_plan`); a Dirichlet node is g."""
    if bc == PDE_BC_DIRICHLET and pde_on_edge(i, n0, n1, n2, first):
        dst[unsafe_offset=i] = g
        return
    var acc = b[unsafe_offset=i]
    for a in range(first, 3):  # small-loop: the active axes, in axis order
        var nb = pde_neighbor_sum(x, i, a, n0, n1, n2, bc)
        acc = ftz(acc + ftz(identical_mul(pde_pick(a, r0, r1, r2), nb)))
    dst[unsafe_offset=i] = ftz(identical_mul(acc, inv_diag))


@always_inline
def pde_cg_start_point(b: PdePtr, x: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, bc: Int, g: Float32):
    """x_0 = b (the previous step), with g on the Dirichlet nodes."""
    if bc == PDE_BC_DIRICHLET and pde_on_edge(i, n0, n1, n2, first):
        x[unsafe_offset=i] = g
        return
    x[unsafe_offset=i] = b[unsafe_offset=i]


@always_inline
def pde_cg_residual_point(b: PdePtr, x: PdePtr, r: PdePtr, p: PdePtr, i: Int, n0: Int, n1: Int, n2: Int,
                          first: Int, bc: Int, diag: Float32, r0: Float32, r1: Float32, r2: Float32):
    """r_0 = p_0 = b - A x_0; zero on the Dirichlet nodes (they are known, not unknowns)."""
    if bc == PDE_BC_DIRICHLET and pde_on_edge(i, n0, n1, n2, first):
        r[unsafe_offset=i] = Float32(0)
        p[unsafe_offset=i] = Float32(0)
        return
    var v = ftz(b[unsafe_offset=i] - pde_operator_value(x, i, n0, n1, n2, first, bc, diag, r0, r1, r2))
    r[unsafe_offset=i] = v
    p[unsafe_offset=i] = v


@always_inline
def pde_cg_product_point(p: PdePtr, q: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, bc: Int,
                         diag: Float32, r0: Float32, r1: Float32, r2: Float32):
    """q = A p; zero on the Dirichlet nodes (p is zero there)."""
    if bc == PDE_BC_DIRICHLET and pde_on_edge(i, n0, n1, n2, first):
        q[unsafe_offset=i] = Float32(0)
        return
    q[unsafe_offset=i] = pde_operator_value(p, i, n0, n1, n2, first, bc, diag, r0, r1, r2)


@always_inline
def pde_cg_update_point(x: PdePtr, r: PdePtr, p: PdePtr, q: PdePtr, i: Int, alpha: Float32):
    """x += alpha p, then r -= alpha q, each product pinned and each sum flushed."""
    x[unsafe_offset=i] = ftz(x[unsafe_offset=i] + ftz(identical_mul(alpha, p[unsafe_offset=i])))
    r[unsafe_offset=i] = ftz(r[unsafe_offset=i] - ftz(identical_mul(alpha, q[unsafe_offset=i])))


@always_inline
def pde_cg_direction_point(r: PdePtr, p: PdePtr, i: Int, beta: Float32):
    """p = r + beta p."""
    p[unsafe_offset=i] = ftz(r[unsafe_offset=i] + ftz(identical_mul(beta, p[unsafe_offset=i])))


@always_inline
def pde_cg_ratio(num: Float32, den: Float32) -> Float32:
    """alpha = rr / pAp and beta = rr' / rr. THE RULE (hazard row 3): a denominator that is not > 0 (zero,
    negative or NaN) or a zero numerator gives 0, so a converged iteration leaves x and p unchanged."""
    if not (den > Float32(0)) or num == Float32(0):
        return Float32(0)
    return identical_div(num, den)


# ---------------------------------------------------------------- the reductions (hazard row 2)


@always_inline
def pde_tree_combine(kind: Int, a: Float32, b: Float32) -> Float32:
    """One pair of the reduction tree: a + b flushed, or the total-order maximum."""
    if kind == PDE_RED_MAX:
        return portable_fmaxf(a, b)
    return ftz(a + b)


@always_inline
def pde_dot_term(x: Float32, y: Float32, w: Float32) -> Float32:
    """One word of a weighted inner product: (x y) w, the product pinned; w is 1 or an exact power of two."""
    var t = ftz(identical_mul(x, y))
    if w != Float32(1):
        t = ftz(identical_mul(t, w))
    return t


#: What a reduction's words are (`pde_reduce_term`): the codes the host tree and the device kernels both pass.
comptime PDE_TERM_VALUE = 0
comptime PDE_TERM_SQ = 1
comptime PDE_TERM_DOT = 2
comptime PDE_TERM_SPEED = 3


@always_inline
def pde_reduce_term(term: Int, a: PdePtr, b: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, bc: Int,
                    grav: Float32) -> Float32:
    """Word i of a reduction's input: the value a_i, the weighted square of a_i, the weighted product a_i b_i, or
    the shallow-water speed of cell i of the state a (n0 n1 n2 cells)."""
    if term == PDE_TERM_SQ:
        var x = a[unsafe_offset=i]
        return pde_dot_term(x, x, pde_weight(i, n0, n1, n2, first, bc))
    if term == PDE_TERM_DOT:
        return pde_dot_term(a[unsafe_offset=i], b[unsafe_offset=i], pde_weight(i, n0, n1, n2, first, bc))
    if term == PDE_TERM_SPEED:
        return pde_sw_cell_speed(a, n0 * n1 * n2, i, grav)
    return a[unsafe_offset=i]


# ---------------------------------------------------------------- advection


@always_inline
def pde_upwind_point(src: PdePtr, dst: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, bc: Int, g: Float32,
                     nu0: Float32, nu1: Float32, nu2: Float32):
    """One first-order upwind step of u_t + c . grad u = 0: u - nu_a (u - left) for nu_a >= 0, u - nu_a (right - u)
    for nu_a < 0, the active axes in axis order, nu_a = c_a dt / dx_a (an input word: hazard row 3)."""
    if bc == PDE_BC_DIRICHLET and pde_on_edge(i, n0, n1, n2, first):
        dst[unsafe_offset=i] = g
        return
    var u = src[unsafe_offset=i]
    var acc = u
    for a in range(first, 3):  # small-loop: the active axes, in axis order
        var nu = pde_pick(a, nu0, nu1, nu2)
        var d: Float32
        if nu >= Float32(0):
            d = ftz(u - src[unsafe_offset=pde_neighbor(i, a, -1, n0, n1, n2, bc)])
        else:
            d = ftz(src[unsafe_offset=pde_neighbor(i, a, 1, n0, n1, n2, bc)] - u)
        acc = ftz(acc - ftz(identical_mul(nu, d)))
    dst[unsafe_offset=i] = acc


@always_inline
def pde_lax_wendroff_point(src: PdePtr, dst: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, bc: Int,
                           g: Float32, h0: Float32, h1: Float32, h2: Float32, q0: Float32, q1: Float32, q2: Float32,
                           k01: Float32, k02: Float32, k12: Float32):
    """One Lax-Wendroff step (the second-order Taylor step, cross derivatives included): for each active axis in
    axis order, acc -= h_a (right - left) then acc += q_a ((left + right) - (u + u)), h_a = nu_a / 2,
    q_a = nu_a^2 / 2; then for each pair a < b in order (0, 1), (0, 2), (1, 2),
    acc += k_ab ((u[+a+b] - u[+a-b]) - (u[-a+b] - u[-a-b])), k_ab = nu_a nu_b / 4. The coefficients are made once
    on the host (`pde_plan`)."""
    if bc == PDE_BC_DIRICHLET and pde_on_edge(i, n0, n1, n2, first):
        dst[unsafe_offset=i] = g
        return
    var u = src[unsafe_offset=i]
    var acc = u
    for a in range(first, 3):  # small-loop: the active axes, in axis order
        var ul = src[unsafe_offset=pde_neighbor(i, a, -1, n0, n1, n2, bc)]
        var ur = src[unsafe_offset=pde_neighbor(i, a, 1, n0, n1, n2, bc)]
        acc = ftz(acc - ftz(identical_mul(pde_pick(a, h0, h1, h2), ftz(ur - ul))))
        acc = ftz(acc + ftz(identical_mul(pde_pick(a, q0, q1, q2), ftz(ftz(ul + ur) - ftz(u + u)))))
    for a in range(first, 3):  # small-loop: the axis pairs a < b, in order
        for b in range(a + 1, 3):  # small-loop: the second axis of the pair
            var k = k01 if (a == 0 and b == 1) else (k02 if a == 0 else k12)
            var ip = pde_neighbor(i, a, 1, n0, n1, n2, bc)
            var im = pde_neighbor(i, a, -1, n0, n1, n2, bc)
            var upp = src[unsafe_offset=pde_neighbor(ip, b, 1, n0, n1, n2, bc)]
            var upm = src[unsafe_offset=pde_neighbor(ip, b, -1, n0, n1, n2, bc)]
            var ump = src[unsafe_offset=pde_neighbor(im, b, 1, n0, n1, n2, bc)]
            var umm = src[unsafe_offset=pde_neighbor(im, b, -1, n0, n1, n2, bc)]
            var cross = ftz(ftz(upp - upm) - ftz(ump - umm))
            acc = ftz(acc + ftz(identical_mul(k, cross)))
    dst[unsafe_offset=i] = acc


# ---------------------------------------------------------------- the wave equation


@always_inline
def pde_wave_start_point(src: PdePtr, vel: PdePtr, dst: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int,
                         bc: Int, g: Float32, dt: Float32, hs0: Float32, hs1: Float32, hs2: Float32):
    """The first step of u_tt = c^2 lap u from u^0 and the initial velocity v: u + dt v, then + hs_a
    ((left + right) - (u + u)) for the active axes in axis order, hs_a = s_a / 2, s_a = (c dt / dx_a)^2."""
    if bc == PDE_BC_DIRICHLET and pde_on_edge(i, n0, n1, n2, first):
        dst[unsafe_offset=i] = g
        return
    var u = src[unsafe_offset=i]
    var acc = ftz(u + ftz(identical_mul(dt, vel[unsafe_offset=i])))
    for a in range(first, 3):  # small-loop: the active axes, in axis order
        acc = ftz(acc + ftz(identical_mul(pde_pick(a, hs0, hs1, hs2), pde_second_diff(src, i, u, a, n0, n1, n2,
                                                                                      bc))))
    dst[unsafe_offset=i] = acc


@always_inline
def pde_leapfrog_point(prev: PdePtr, cur: PdePtr, dst: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int,
                       bc: Int, g: Float32, s0: Float32, s1: Float32, s2: Float32):
    """One leapfrog step: (u + u) - u_prev, then + s_a ((left + right) - (u + u)) for the active axes in axis
    order."""
    if bc == PDE_BC_DIRICHLET and pde_on_edge(i, n0, n1, n2, first):
        dst[unsafe_offset=i] = g
        return
    var u = cur[unsafe_offset=i]
    var acc = ftz(ftz(u + u) - prev[unsafe_offset=i])
    for a in range(first, 3):  # small-loop: the active axes, in axis order
        acc = ftz(acc + ftz(identical_mul(pde_pick(a, s0, s1, s2), pde_second_diff(cur, i, u, a, n0, n1, n2, bc))))
    dst[unsafe_offset=i] = acc


@always_inline
def pde_copy_point(src: PdePtr, dst: PdePtr, i: Int):
    dst[unsafe_offset=i] = src[unsafe_offset=i]


@always_inline
def pde_fill_point(dst: PdePtr, i: Int, value: Float32):
    dst[unsafe_offset=i] = value


# ---------------------------------------------------------------- the shallow-water equations (2-D)
# The state is one buffer of three planes of N = ny nx cells: depth h (plane 0), x momentum hu (plane 1, along
# axis 1 of the (ny, nx) array) and y momentum hv (plane 2, along axis 0). A face flux is made by `pde_sw_face`
# from (left, right) in the axis's increasing direction; the two cells that share a face call it with the same
# words in the same order, so the flux that leaves one enters the other word for word.

comptime PdeSw = SIMD[DType.float32, 4]


@always_inline
def pde_sw_vel(h: Float32, m: Float32) -> Float32:
    """m / h, or 0 for a dry cell (h not > 0: hazard row 3)."""
    if h > Float32(0):
        return identical_div(m, h)
    return Float32(0)


@always_inline
def pde_sw_celerity(grav: Float32, h: Float32) -> Float32:
    """sqrt(g max(h, 0))."""
    var hp = h if h > Float32(0) else Float32(0)
    return identical_sqrt(ftz(identical_mul(grav, hp)))


@always_inline
def pde_sw_cell_speed(state: PdePtr, cells: Int, j: Int, grav: Float32) -> Float32:
    """The fastest signal of cell j: the total-order maximum of |u| + c and |v| + c."""
    var h = state[unsafe_offset=j]
    var c = pde_sw_celerity(grav, h)
    var su = ftz(abs(pde_sw_vel(h, state[unsafe_offset=cells + j])) + c)
    var sv = ftz(abs(pde_sw_vel(h, state[unsafe_offset=2 * cells + j])) + c)
    return portable_fmaxf(su, sv)


@always_inline
def pde_sw_load(state: PdePtr, cells: Int, j: Int, normal: Int) -> PdeSw:
    """Cell j as (h, normal momentum, tangential momentum, 0) for the face direction `normal` (1: x, hu normal;
    0: y, hv normal)."""
    var h = state[unsafe_offset=j]
    var hu = state[unsafe_offset=cells + j]
    var hv = state[unsafe_offset=2 * cells + j]
    if normal == 1:
        return PdeSw(h, hu, hv, Float32(0))
    return PdeSw(h, hv, hu, Float32(0))


@always_inline
def pde_sw_ghost(state: PdePtr, cells: Int, j: Int, c: Int, n: Int, stride: Int, d: Int, normal: Int,
                 bc: Int) -> PdeSw:
    """The neighbour of cell j (coordinate c of n along the face's axis) at offset d, in the face's frame: the cell
    itself, or across the grid's edge the periodic wrap, the wall mirror (normal momentum negated) or the
    extrapolated copy (Clawpack's 'periodic', 'wall', 'extrap')."""
    var k = c + d
    if k >= 0 and k < n:
        return pde_sw_load(state, cells, j + d * stride, normal)
    if bc == PDE_SW_PERIODIC:
        var w = n - 1 if k < 0 else 0
        return pde_sw_load(state, cells, j + (w - c) * stride, normal)
    var s = pde_sw_load(state, cells, j, normal)
    if bc == PDE_SW_WALL:
        return PdeSw(s[0], -s[1], s[2], Float32(0))
    return s


@always_inline
def pde_sw_flux(s: PdeSw, half_g: Float32) -> PdeSw:
    """The physical flux along the normal in the face's frame: (m_n, m_n u_n + g h^2 / 2, m_n u_t, 0), with
    u = m / h (0 for a dry cell)."""
    var un = pde_sw_vel(s[0], s[1])
    var ut = pde_sw_vel(s[0], s[2])
    var press = ftz(identical_mul(half_g, ftz(identical_mul(s[0], s[0]))))
    return PdeSw(s[1], ftz(ftz(identical_mul(s[1], un)) + press), ftz(identical_mul(s[1], ut)), Float32(0))


@always_inline
def pde_sw_face(left: PdeSw, right: PdeSw, grav: Float32, half_g: Float32) -> PdeSw:
    """Rusanov's (local Lax-Friedrichs) flux between `left` and `right`: per component
    (1/2) ((F_L + F_R) - a (U_R - U_L)), a = the total-order maximum of |u_n| + c of the two cells (hazard row 3)."""
    var al = ftz(abs(pde_sw_vel(left[0], left[1])) + pde_sw_celerity(grav, left[0]))
    var ar = ftz(abs(pde_sw_vel(right[0], right[1])) + pde_sw_celerity(grav, right[0]))
    var a = portable_fmaxf(al, ar)
    var fl = pde_sw_flux(left, half_g)
    var fr = pde_sw_flux(right, half_g)
    return PdeSw(_pde_sw_half(fl[0], fr[0], a, left[0], right[0]), _pde_sw_half(fl[1], fr[1], a, left[1], right[1]),
                 _pde_sw_half(fl[2], fr[2], a, left[2], right[2]), Float32(0))


@always_inline
def _pde_sw_half(fl: Float32, fr: Float32, a: Float32, ul: Float32, ur: Float32) -> Float32:
    """(1/2) ((fl + fr) - a (ur - ul)), in this order."""
    var jump = ftz(identical_mul(a, ftz(ur - ul)))
    return ftz(identical_mul(Float32(0.5), ftz(ftz(fl + fr) - jump)))


@always_inline
def pde_sw_point(src: PdePtr, dst: PdePtr, j: Int, ny: Int, nx: Int, bc: Int, grav: Float32, half_g: Float32,
                 ly: Float32, lx: Float32):
    """One finite-volume step of cell j: U - ly (G_top - G_bottom) along axis 0, then - lx (F_right - F_left) along
    axis 1, per component (h, hu, hv), each product pinned; ly = dt / dy, lx = dt / dx."""
    var cells = ny * nx
    var cy = j // nx
    var cx = j % nx
    # axis 0 (y): normal momentum hv, frame (h, hv, hu)
    var my = pde_sw_load(src, cells, j, 0)
    var gb = pde_sw_face(pde_sw_ghost(src, cells, j, cy, ny, nx, -1, 0, bc), my, grav, half_g)
    var gt = pde_sw_face(my, pde_sw_ghost(src, cells, j, cy, ny, nx, 1, 0, bc), grav, half_g)
    # axis 1 (x): normal momentum hu, frame (h, hu, hv)
    var mx = pde_sw_load(src, cells, j, 1)
    var fl = pde_sw_face(pde_sw_ghost(src, cells, j, cx, nx, 1, -1, 1, bc), mx, grav, half_g)
    var fr = pde_sw_face(mx, pde_sw_ghost(src, cells, j, cx, nx, 1, 1, 1, bc), grav, half_g)
    # back to (h, hu, hv): the y frame's component 1 is hv, 2 is hu; the x frame's component 1 is hu, 2 is hv
    var dgy = PdeSw(ftz(gt[0] - gb[0]), ftz(gt[2] - gb[2]), ftz(gt[1] - gb[1]), Float32(0))
    var dfx = PdeSw(ftz(fr[0] - fl[0]), ftz(fr[1] - fl[1]), ftz(fr[2] - fl[2]), Float32(0))
    for k in range(3):  # small-loop: the three components, in order
        var acc = src[unsafe_offset=k * cells + j]
        acc = ftz(acc - ftz(identical_mul(ly, dgy[k])))
        acc = ftz(acc - ftz(identical_mul(lx, dfx[k])))
        dst[unsafe_offset=k * cells + j] = acc


@always_inline
def pde_sw_step_scalars(s: PdePtr, adaptive: Bool, cfl: Float32, dmin: Float32, dx: Float32, dy: Float32):
    """The step's scalars in the block s = [speed max, dt, dt / dx, dt / dy, t]: with `adaptive`,
    dt = cfl dmin / s[0] (0 when the maximum is not > 0: hazard row 3), else s[1] as the plan wrote it; then the two
    ratios, then t += dt. One thread on the device, the host's one call per step."""
    var dt = s[unsafe_offset=1]
    if adaptive:
        var smax = s[unsafe_offset=0]
        if smax > Float32(0):
            dt = identical_div(ftz(identical_mul(cfl, dmin)), smax)
        else:
            dt = Float32(0)
        s[unsafe_offset=1] = dt
    s[unsafe_offset=2] = identical_div(dt, dx)
    s[unsafe_offset=3] = identical_div(dt, dy)
    s[unsafe_offset=4] = ftz(s[unsafe_offset=4] + dt)


# ---------------------------------------------------------------- the spectral solvers (periodic box)
# A spectral field is n complex words (interleaved float32 pairs) over the same (n0, n1, n2) grid. The FFT is the
# tree's (x_fft/: the host and device passes); the bodies below are the pointwise work between the passes.


@always_inline
def pde_freq(c: Int, n: Int) -> Int:
    """numpy.fft.fftfreq's signed index of coordinate c of n: c for c < (n + 1) // 2, else c - n."""
    if c < (n + 1) // 2:
        return c
    return c - n


@always_inline
def pde_wavenumber2(i: Int, n0: Int, n1: Int, n2: Int, first: Int, k0: Float32, k1: Float32, k2: Float32) -> Float32:
    """|k|^2 of element i: the sum over the active axes in axis order of (m_a kf_a)^2, kf_a = 2 pi / L_a (made once
    on the host), each product pinned."""
    var acc = Float32(0)
    for a in range(first, 3):  # small-loop: the active axes, in axis order
        var m = pde_freq(pde_coord(i, n1, n2, a), pde_extent(n0, n1, n2, a))
        var k = ftz(identical_mul(Float32(m), pde_pick(a, k0, k1, k2)))
        acc = ftz(acc + ftz(identical_mul(k, k)))
    return acc


@always_inline
def pde_real_to_complex_point(src: PdePtr, dst: PdePtr, i: Int):
    dst[unsafe_offset=2 * i] = src[unsafe_offset=i]
    dst[unsafe_offset=2 * i + 1] = Float32(0)


@always_inline
def pde_complex_real_point(src: PdePtr, dst: PdePtr, i: Int):
    """The real part of complex element i."""
    dst[unsafe_offset=i] = src[unsafe_offset=2 * i]


@always_inline
def pde_square_point(src: PdePtr, dst: PdePtr, i: Int):
    """(re^2, 0) of complex element i: the pointwise square of the real field (Burgers' nonlinear term)."""
    var re = src[unsafe_offset=2 * i]
    dst[unsafe_offset=2 * i] = ftz(identical_mul(re, re))
    dst[unsafe_offset=2 * i + 1] = Float32(0)


@always_inline
def pde_poisson_point(z: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, k0: Float32, k1: Float32,
                      k2: Float32):
    """u^_k = -f^_k / |k|^2; the zero mode is 0 (the mean-free solution: hazard row 3)."""
    var kk = pde_wavenumber2(i, n0, n1, n2, first, k0, k1, k2)
    if kk == Float32(0):
        z[unsafe_offset=2 * i] = Float32(0)
        z[unsafe_offset=2 * i + 1] = Float32(0)
        return
    var m = identical_div(Float32(-1), kk)
    z[unsafe_offset=2 * i] = ftz(identical_mul(z[unsafe_offset=2 * i], m))
    z[unsafe_offset=2 * i + 1] = ftz(identical_mul(z[unsafe_offset=2 * i + 1], m))


@always_inline
def pde_heat_spectral_point(z: PdePtr, i: Int, n0: Int, n1: Int, n2: Int, first: Int, k0: Float32, k1: Float32,
                            k2: Float32, dt_total: Float32):
    """u^_k(t) = u^_k(0) exp(-D t |k|^2): the exact solution of the heat equation on the periodic box;
    dt_total = D t (made once on the host)."""
    var kk = pde_wavenumber2(i, n0, n1, n2, first, k0, k1, k2)
    var m = identical_exp(-ftz(identical_mul(dt_total, kk)))
    z[unsafe_offset=2 * i] = ftz(identical_mul(z[unsafe_offset=2 * i], m))
    z[unsafe_offset=2 * i + 1] = ftz(identical_mul(z[unsafe_offset=2 * i + 1], m))


@always_inline
def pde_dealias_point(z: PdePtr, i: Int, n: Int):
    """Orszag's two-thirds rule on a 1-D spectrum: the modes with |m| > n // 3 are zeroed (an integer test)."""
    var m = pde_freq(i, n)
    if m > n // 3 or -m > n // 3:
        z[unsafe_offset=2 * i] = Float32(0)
        z[unsafe_offset=2 * i + 1] = Float32(0)


@always_inline
def pde_burgers_point(z: PdePtr, q: PdePtr, i: Int, n: Int, kf: Float32, half_dt: Float32, nu_dt: Float32):
    """One implicit-explicit Euler step of u_t + (u^2 / 2)_x = nu u_xx on mode i of n: the nonlinear term explicit,
    the diffusion implicit: u^_k <- (u^_k - (dt / 2) i k q^_k) / (1 + nu dt k^2), q^ = FFT(u^2); the modes the
    two-thirds rule removes stay zero. With c = (dt / 2) k: re <- (re + c q_im) / den, im <- (im - c q_re) / den,
    den = 1 + (nu dt) k^2, in this order."""
    var m = pde_freq(i, n)
    if m > n // 3 or -m > n // 3:
        z[unsafe_offset=2 * i] = Float32(0)
        z[unsafe_offset=2 * i + 1] = Float32(0)
        return
    var k = ftz(identical_mul(Float32(m), kf))
    var c = ftz(identical_mul(half_dt, k))
    var den = ftz(Float32(1) + ftz(identical_mul(nu_dt, ftz(identical_mul(k, k)))))
    var re = ftz(z[unsafe_offset=2 * i] + ftz(identical_mul(c, q[unsafe_offset=2 * i + 1])))
    var im = ftz(z[unsafe_offset=2 * i + 1] - ftz(identical_mul(c, q[unsafe_offset=2 * i])))
    z[unsafe_offset=2 * i] = identical_div(re, den)
    z[unsafe_offset=2 * i + 1] = identical_div(im, den)
