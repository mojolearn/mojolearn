# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF LEADING SINGULAR VECTORS (lane w1432, 2027-01-01): the adjoint of steps.mojo `tn_right`, where a decomposition starts from them.

  the vectors   Of W = U S V' (V of all min(rows, columns) values, s descending) the kept v_j move by
                    dv_j = sum over i != j of v_i (v_i' dM v_j) / (s_j^2 - s_i^2) + (1 - V V') dM v_j / s_j^2,     M = W'W,
                so with G their gradient, P_ij = (V'G)_ij / (s_j^2 - s_i^2), 0 at i = j, and H = V P + (G - V V'G) / s_j^2, W's gradient is
                    W V_k H' + W V P V_k'.
                A kept value that another one equals, or that is 0, has no vector of its own: refused in words
  a drawn range ('randomized_svd') The vectors are B x, B the range's basis and x those of W B, and depend on B's range alone. The gradient of such
                a function in B = qr(Y) goes to Y as (1 - B B') G R^-T, so each round is gone back along with no more than its triangle; the drawn
                numbers are held. Where the range holds the whole space, or its least value is below 1/64 of the last one kept, the vectors are W's own:
                the range's error is of the fifth power of the values' ratio (Halko, Martinsson and Tropp 2011), below float32's spacing, and the
                triangles of what is left would be divided by. Then W's own formula is taken

CARE: once a mode of a call; the host reads the singular values, one copy a mode. State: none. Unsafe memory operations: none."""
from gemm.linalg_fn_entry import _svd_own
from tensordec.steps import (
    TN_OVER, TN_POWERS, TN_RANDOMIZED, tn_first, tn_range, tn_refused, tn_repeated, tn_signed, tn_solved,
)
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_DIV, OP_MUL, OP_SUB

#: two values nearer than this share of the largest are equal to a float32 decomposition: sixteen spacings at 1
comptime _EQUAL = Float32(1.9073486328125e-06)


def _values_apart(mut kit: LinKit, s: Int, k: Int, who: String) raises:
    """Refuses, where one of the k values kept is 0 or another one's equal."""
    var count = kit.n(s)
    var p = kit.ptr(s)
    var bar = p[unsafe_offset=0] * _EQUAL
    for j in range(k):  # small-loop(the values kept)
        var here = p[unsafe_offset=j]
        if not (here > bar) or (j + 1 < count and not (here - p[unsafe_offset=j + 1] > bar)):
            raise tn_refused(who, "init='svd' begins with singular vectors, and number " + String(j + 1) + " of an unfolding's values is 0 or equals "
                + "the next one: its vector is then any of many and has no gradient. Begin with init='random' or with init_factors")


def _vectors_back(mut kit: LinKit, w: Int, v: Int, s: Int, g: Int) raises -> Int:
    """W's gradient (module note), v (columns, p) and s all p vectors and values, g (columns, k)."""
    var k = kit.c(g)
    var p = kit.n(s)
    var line = kit.reshape(s, 1, p)
    var kept = tn_first(kit, v, k)
    var kept_line = tn_first(kit, line, k)
    var s_i = tn_repeated(kit, line, k)          # (p, k)
    var turned = tn_repeated(kit, kept_line, p)  # (k, p)
    var s_j = kit.transpose(turned)
    var less = kit.ew(OP_SUB, s_j, s_i)
    var more = kit.ew(OP_ADD, s_j, s_i)
    var apart = kit.ew(OP_MUL, less, more)
    var inside = kit.mm(v, g, ta=True)
    var part = kit.ew(OP_DIV, inside, apart)     # (the kit's x / 0 is 0: i = j)
    var seen = kit.mm(v, inside)
    var beside = kit.ew(OP_SUB, g, seen)
    var squares = kit.ew(OP_MUL, kept_line, kept_line)
    var outside = kit.ew(OP_DIV, beside, squares)
    var along = kit.mm(v, part)
    var h = kit.ew(OP_ADD, along, outside)
    var whole = kit.mm(w, v)
    var first = tn_first(kit, whole, k)
    var one = kit.mm(first, h, tb=True)
    var moved = kit.mm(whole, part)
    var two = kit.mm(moved, kept, tb=True)
    return kit.ew(OP_ADD, one, two)


def _basis_back(mut kit: LinKit, q: Int, g: Int, r: Int) raises -> Int:
    """(1 - Q Q') G R^-T: the gradient in Y = Q R of what depends on Q's range alone."""
    var inside = kit.mm(q, g, ta=True)
    var seen = kit.mm(q, inside)
    var beside = kit.ew(OP_SUB, g, seen)
    var right = kit.transpose(beside)
    var solved = tn_solved(kit, r, right)
    return kit.transpose(solved)


def _range_back(mut kit: LinKit, w: Int, base: Int, way: List[Int], g: Int) raises -> Int:
    """W's gradient through steps.mojo `tn_range`, g that of its basis."""
    var at = len(way) - 1
    var y_bar = _basis_back(kit, base, g, way[at])
    var total = -1
    for _ in range(TN_POWERS):  # driver-loop: over the rounds, the last one first
        at -= 4
        var q = way[at]
        var across = way[at + 2]
        var by_y = kit.mm(across, y_bar, tb=True)
        total = by_y if total < 0 else kit.ew(OP_ADD, total, by_y)
        var across_bar = kit.mm(w, y_bar)
        var z_bar = _basis_back(kit, across, across_bar, way[at + 3])
        var by_z = kit.mm(z_bar, q, tb=True)
        total = kit.ew(OP_ADD, total, by_z)
        var q_bar = kit.mm(w, z_bar, ta=True)
        y_bar = _basis_back(kit, q, q_bar, way[at + 1])
    var by_draws = kit.mm(way[0], y_bar, tb=True)
    return by_draws if total < 0 else kit.ew(OP_ADD, total, by_draws)


def tn_right_back(mut kit: LinKit, w: Int, g: Int, svd: Int, seed: UInt64, stream: Int, who: String) raises -> Int:
    """The gradient of w for that, g (columns, k), of `tn_right`'s k vectors."""
    var rest = kit.r(w)
    var wide = kit.c(w)
    var k = kit.c(g)
    var u = 0
    var s = 0
    var vt = 0
    var columns = min(k + TN_OVER, min(rest, wide))
    if svd == TN_RANDOMIZED and columns < min(rest, wide):
        var way = List[Int]()
        var base = tn_range(kit, w, columns, seed, stream, way)
        var small = kit.mm(w, base)
        _svd_own(kit, small, rest, columns, u, s, vt)
        var p = kit.ptr(s)
        if p[unsafe_offset=columns - 1] * Float32(64.0) > p[unsafe_offset=k - 1]:
            _values_apart(kit, s, k, who)
            # the signs are those of the vectors themselves
            var v = kit.mm(base, vt, tb=True)
            var signs = kit.absmax_signs(v, True)
            var x = kit.transpose(vt)
            x = kit.ew(OP_MUL, x, signs)
            var kept = tn_first(kit, x, k)
            var x_bar = kit.mm(base, g, ta=True)
            var small_bar = _vectors_back(kit, small, x, s, x_bar)
            var base_bar = kit.mm(g, kept, tb=True)
            var by_small = kit.mm(w, small_bar, ta=True)
            base_bar = kit.ew(OP_ADD, base_bar, by_small)
            var through = _range_back(kit, w, base, way, base_bar)
            var beside = kit.mm(small_bar, base, tb=True)
            return kit.ew(OP_ADD, through, beside)
    _svd_own(kit, w, rest, wide, u, s, vt)
    _values_apart(kit, s, k, who)
    var v = kit.transpose(vt)
    v = tn_signed(kit, v)
    return _vectors_back(kit, w, v, s, g)
