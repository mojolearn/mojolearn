# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SOLVE WHOSE PRECONDITIONER IS A SOLVE, whose preconditioner is a solve, to any depth, inside one unit of work (lane
w1062a, 2026-12-28): scipy.optimize's KrylovJacobian(inner_M=InverseJacobian(KrylovJacobian(inner_M=...))).

WHAT IT COMPUTES. M_1 v, where M_k is the inverse of the matrix J as level k's Krylov method finds it from 0, to its own
limit of steps (scipy's solve with tol=0): y with J M_(k+1) y = v, and the answer M_(k+1) y. Behind the last level stands
the caller's own preconditioner T, or none (`KrylovNestLeaf.close`).

HOW. Every product a level asks for is itself a chain of solves on the levels behind it, and so is the end of each solve.
A kernel has no recursion, and a call written out for each level and method would hold their product of copies: so a level
is a FRAME of words that says where its solve stands, one step function (`_step`) takes the solve of one frame from one
product to the next, and one loop (`nest_times`) decides which frame runs. The loop holds one site of the matrix's
product, whatever the depth. The steps between the products are the parts of spectral/krylov_unit.mojo, one body with its
solvers.

A request goes down: level k's vector z becomes the right-hand side of level k + 1, asked for BY k. A solve that ends goes
down too: its y is the right-hand side of the next level, asked for by the same one as itself, for M_(k+1) y is what that
one waits for. Behind the last level T is applied, then J, and the one that asked goes on; level 0 is the caller, who has
T's answer.

No launch, no allocation, no state; the frames are the caller's words. A LEAF, as krylov_unit.mojo is."""
from spectral.krylov_cells import KW_STATE, KW_WORDS, MR_STATE
from spectral.krylov_unit import (
    KrylovMap, LgmresPlaces, SV_P, SV_Q, SV_T, SV_U, SV_V, UNIT_BICGSTAB, UNIT_TFQMR, bicgstab_first,
    bicgstab_second, bicgstab_third, cgs_first, cgs_second, cgs_third, lgmres_close, lgmres_open, lgmres_take, lgmres_vector,
    minres_first, minres_open, minres_second, short_open, tfqmr_half, tfqmr_odd, tfqmr_opened, unit_lgmres_scratch,
    unit_short_scratch,
)
from x_decomp.cells import F32Ptr

#: a level's method (gmres is lgmres without corrections, outer 0)
comptime NEST_LGMRES = 0
comptime NEST_GMRES = 1
comptime NEST_BICGSTAB = 2
comptime NEST_CGS = 3
comptime NEST_MINRES = 4
comptime NEST_TFQMR = 5

#: a level as its caller gives it: the method, its steps, lgmres' corrections
comptime NEST_GIVEN = 3

# a frame's words; behind them the right-hand side, the solution, the vector before the matrix, and the solver's own scratch
comptime _METHOD = 0
comptime _INNER = 1
comptime _OUTER = 2
comptime _HELD = 3       # lgmres' ring, kept from one solve to the next
comptime _SLOT = 4
comptime _STAGE = 5      # which part comes after the product asked for
comptime _COUNT = 6      # the steps made; lgmres: the columns
comptime _CANDIDATE = 7
comptime _BY = 8         # the level that waits for this one's chain; 0: the caller
comptime _TARGET = 9     # where the product goes: the number of a vector behind the scratch's first words
comptime _FRAME = 10


trait KrylovNestLeaf(KrylovMap):
    """The matrix J as its product, and what stands behind the last level."""

    def close(self, v: F32Ptr, dst: F32Ptr):
        """dst = T v (v itself where there is no T); `dst` is never v."""
        ...


@always_inline
def nest_level_words(n: Int, inner: Int, outer: Int) -> Int:
    return _FRAME + 3 * n + max(unit_lgmres_scratch(n, inner, outer), unit_short_scratch(n))


@always_inline
def _behind(f: F32Ptr, n: Int) -> F32Ptr:
    """The frame behind frame f."""
    return f.unsafe_offset(nest_level_words(n, Int(f[unsafe_offset=_INNER]), Int(f[unsafe_offset=_OUTER])))


@always_inline
def _frame(nest: F32Ptr, n: Int, level: Int) -> F32Ptr:
    """Frame `level`, from 1."""
    var f = nest.unsafe_offset(1)
    for _ in range(level - 1):  # small-loop(the levels before it)
        f = _behind(f, n)
    return f


@always_inline
def nest_lay(nest: F32Ptr, given: F32Ptr, depth: Int, n: Int) -> F32Ptr:
    """The frames of `depth` levels at `nest`, from NEST_GIVEN words a level, with no correction kept; where they end."""
    nest[unsafe_offset=0] = Float32(depth)
    var f = nest.unsafe_offset(1)
    for k in range(depth):  # small-loop(the levels)
        for e in range(NEST_GIVEN):  # small-loop(a level's settings)
            f[unsafe_offset=_METHOD + e] = given[unsafe_offset=k * NEST_GIVEN + e]
        for e in range(_HELD, _FRAME):  # small-loop(the frame's own words)
            f[unsafe_offset=e] = Float32(0)
        f = _behind(f, n)
    return f


@always_inline
def nest_end(nest: F32Ptr, n: Int) -> F32Ptr:
    """Where the frames end (`nest_lay`)."""
    return _frame(nest, n, Int(nest[unsafe_offset=0]) + 1)


@always_inline
def _asks(f: F32Ptr, stage: Int, count: Int, target: Int) -> Bool:
    f[unsafe_offset=_STAGE] = Float32(stage)
    f[unsafe_offset=_COUNT] = Float32(count)
    f[unsafe_offset=_TARGET] = Float32(target)
    return True


@always_inline
def _step(f: F32Ptr, n: Int, fresh: Bool, mut z: F32Ptr) -> Bool:
    """The solve of frame f from its start (`fresh`), or from the product it asked for, to the next product: True, of z into
    the vector _TARGET; or to its end: False, the solution stands behind the right-hand side."""
    var method = Int(f[unsafe_offset=_METHOD])
    var inner = Int(f[unsafe_offset=_INNER])
    var stage = Int(f[unsafe_offset=_STAGE])
    var count = Int(f[unsafe_offset=_COUNT])
    var b = f.unsafe_offset(_FRAME)
    var x = b.unsafe_offset(n)
    var w = b.unsafe_offset(3 * n)
    if method <= NEST_GMRES:
        var outer = Int(f[unsafe_offset=_OUTER])
        var at = LgmresPlaces(n, inner, outer)
        var held = Int(f[unsafe_offset=_HELD])
        var candidate = Int(f[unsafe_offset=_CANDIDATE])
        var going = True
        if fresh:
            count = 0
            candidate = 0
            var bound = Float32(0)
            if not lgmres_open(at, b, n, Float32(0), x, w, bound):
                return False
        else:
            going = lgmres_take(at, n, w, held, Float32(0), count, candidate)
        if going and count < at.steps and candidate < held + inner:
            z = lgmres_vector(at, n, w, held, count, candidate)
            f[unsafe_offset=_CANDIDATE] = Float32(candidate)
            return _asks(f, 0, count, at.ld)
        var slot = Int(f[unsafe_offset=_SLOT])
        lgmres_close(at, n, outer, w, x, count, held, slot)
        f[unsafe_offset=_HELD] = Float32(held)
        f[unsafe_offset=_SLOT] = Float32(slot)
        return False
    var r = w.unsafe_offset(KW_WORDS)
    if fresh:
        for i in range(unit_short_scratch(n)):  # native data loop (over the words)
            w[unsafe_offset=i] = Float32(0)
        for i in range(n):  # native data loop (over the elements)
            x[unsafe_offset=i] = Float32(0)
        count = 0
        stage = 0
    if method == NEST_MINRES:
        # (the vectors' numbers: r1, r2 and spare are 0, 1, 2 turned by one a step, last and before 4 and 5 changed about)
        var turn = (count - 1) % 3
        if fresh:
            if not minres_open(b, n, inner, Float32(0), w, r.unsafe_offset(n)):
                return False
        else:
            minres_second(n, x, w, r.unsafe_offset(turn * n), r.unsafe_offset((turn + 1) % 3 * n),
                          r.unsafe_offset((turn + 2) % 3 * n), r.unsafe_offset(3 * n), r.unsafe_offset((5 - count % 2) * n),
                          r.unsafe_offset((4 + count % 2) * n), count)
            if w[unsafe_offset=MR_STATE] != Float32(0) or count >= inner:
                return False
        count += 1
        z = r.unsafe_offset(3 * n)
        minres_first(n, w, r.unsafe_offset(count % 3 * n), z, count)
        return _asks(f, 0, count, (count + 1) % 3)
    if method == NEST_TFQMR:
        if fresh:
            if not short_open[UNIT_TFQMR](b, n, Float32(0), w, r):
                return False
            z = r.unsafe_offset(SV_U * n)
            return _asks(f, 0, 0, SV_Q)
        if stage == 0:
            tfqmr_opened(n, w, r)
        else:
            if count % 2 == 1:
                tfqmr_odd(n, w, r)
            count += 1
        if not tfqmr_half(n, inner, x, w, r, count):
            return False
        z = r.unsafe_offset(SV_U * n)
        return _asks(f, 1, count, SV_Q)
    # bicgstab and cgs: two products a step
    var cgs = method == NEST_CGS
    if fresh:
        if not short_open[UNIT_BICGSTAB](b, n, Float32(0), w, r):  # (cgs starts as it does)
            return False
    elif stage == 1:
        if cgs:
            cgs_second(n, x, w, r)
            z = x
            return _asks(f, 2, count, 0)
        bicgstab_second(n, w, r)
        z = r
        return _asks(f, 2, count, SV_T)
    else:
        if cgs:
            cgs_third(b, n, w, r)
        else:
            bicgstab_third(n, x, w, r)
        count += 1
        if w[unsafe_offset=KW_STATE] != Float32(0) or count >= inner:
            return False
    if cgs:
        cgs_first(n, w, r, count)
    else:
        bicgstab_first(n, w, r, count)
    z = r.unsafe_offset(SV_P * n)
    return _asks(f, 1, count, SV_V)


@always_inline
def nest_times[L: KrylovNestLeaf](A: L, nest: F32Ptr, n: Int, v: F32Ptr, dst: F32Ptr):
    """dst = M_1 v (module note); at least one level."""
    var depth = Int(nest[unsafe_offset=0])
    var level = 1
    var f = _frame(nest, n, 1)
    for i in range(n):  # native data loop (over the elements)
        f[unsafe_offset=_FRAME + i] = v[unsafe_offset=i]
    f[unsafe_offset=_BY] = Float32(0)
    var fresh = True
    while True:  # small-loop(over the products and the solves, bounded by the levels' steps)
        var z = f
        var asks = _step(f, n, fresh, z)
        var by = level if asks else Int(f[unsafe_offset=_BY])
        if not asks:
            z = f.unsafe_offset(_FRAME + n)
        if level < depth:
            f = _behind(f, n)
            level += 1
            for i in range(n):  # native data loop (over the elements)
                f[unsafe_offset=_FRAME + i] = z[unsafe_offset=i]
            f[unsafe_offset=_BY] = Float32(by)
            fresh = True
            continue
        var into = dst
        if by > 0:
            f = _frame(nest, n, by)
            into = f.unsafe_offset(_FRAME + 2 * n)
        A.close(z, into)
        if by == 0:
            return
        A.apply(into, f.unsafe_offset(_FRAME + 3 * n + KW_WORDS + Int(f[unsafe_offset=_TARGET]) * n))
        level = by
        fresh = False
