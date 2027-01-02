# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF A DYNAMIC MODE DECOMPOSITION on the kit of the call's column (lane w1293, 2026-12-31): the thin singular value
decomposition of a real or complex matrix, the rank a caller asks for, the eigenvectors of a small matrix, and the three ways of
finding amplitudes. A matrix is a `KitPair`, the imaginary part absent when it is real; between steps it stays where the kit has it.

  dm_svd       linalg.svd's own route (real) or the complex one (decomposition/cplx_run.mojo)
  dm_eigen     A = Z T Z^H (linalg.schur's run), then T (I + U) = (I + U) D for the strictly upper U: the Sylvester recurrence
               T U + U (-D) = -(T - D) of decomposition/tri_wave_cells.mojo, whose entries on and below the diagonal are 0. The
               vectors Z (I + U) are taken to length 1. Two eigenvalues closer than float32's rounding of the largest are taken to
               be that far apart, as LAPACK's trevc does
  amplitudes   of the snapshot x: the least squares solution of Phi b = x, by Phi's singular values; over all snapshots: P b = q
               with P = (Phi^H Phi) o conj(V V^H), q = conj(diag(V X^H Phi)), V the powers (Jovanovic, Schmid and Nichols 2014,
               equations 9 and 10); with a penalty gamma |b|_1 on top, by their ADMM and the least squares on the modes it keeps

ON A KIT OF BINARY64 NUMBERS (`kit.wide`; lane S10e) the same steps, with three differences. The eigenvectors are linalg.eig's own of
dtype='float64', asked by name. The complex iterations are float32's (decomposition/cplx_run.mojo), so complex snapshots are refused
where their singular values are asked; a least squares problem with complex modes is solved in its real form, [[X, -Y], [Y, X]] over
(re, im), whose shortest solution is the complex one's. The kit's solve is the singular value one (x_decomp/linalg_ops_kit_run.mojo
`gesv`). The numbers the host decides by are Float64 in both widths, and what it makes of them is rounded to the kit's (`dm_kept`).

THE HOST reads the singular values and the eigenvalues, a number a mode: the rank, the order of the modes and the end of an
iteration are decided by them. CARE: once a fit; the loops are over modes. No state."""
from std.math import isfinite
from checks.numerics import pinned_mul_f64
from core.d64_words import dsqrt64, dv, dw
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.library_call import LibraryCall, library_field
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SCHEMA_VALUE_TEXT, SchemaValue
from core.result_store import result_at
from core.verify_c import verify_c_result_free
from decomposition.eig_general_cells import GE_EPS, GE_PIVOT_MIN, ge_hypot
from decomposition.planar_kit import (
    KitPair, MxIntPtr, mx_above, mx_adjoint, mx_beside, mx_cols, mx_ew, mx_joined, mx_joined_there, mx_keep, mx_lend, mx_mul, mx_on,
    mx_operand, mx_over, mx_real_form, mx_rows, mx_scaled, mx_schur_of, mx_solve,
)
from decomposition.tri_wave_cells import TW_SYLVESTER
from decomposition.tri_wave_run import Planar, tw_diagonal, tw_run
from gemm.linalg_fn_entry import _kit
from interpolative.decompose import ip_columns, ip_index, ip_pairs, ip_svd
from x_decomp.cells import OP_SOFT, OP_SQ, OP_SQRT
from x_decomp.eigh_tridiag_cells import tf_mul
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_DIV, OP_MUL, OP_SCALE, OP_SUB

#: the iterations of the penalized amplitudes between two looks at how far they moved
comptime DM_ADMM_LOOK = 16


def dm_refused(who: String, text: String) -> Error:
    return Error("ValueError: mojolearn.dmd." + who + ": " + text)


def dm_finite(mut kit: LinKit, x: KitPair, who: String, what: String) raises:
    """Refuses a product that left the kit's format: one scan a part, where it lies."""
    for part in range(2):  # small-loop(the two parts)
        var m = x.re if part == 0 else x.im
        if m < 0:
            continue
        var fine: Bool
        if kit.resident:
            fine = kit.finite(m)
        elif kit.wide:
            fine = host_all_finite_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=kit.addr(m)), kit.n(m))
        else:
            fine = host_all_finite_f32(kit.ptr(m), kit.n(m))
        if not fine:
            raise dm_refused(who, what + " is not finite in " + (String("float64") if kit.wide else String("float32")))


@always_inline
def dm_kept(value: Float64, wide: Bool) -> Float64:
    """`value` rounded to a kit's numbers."""
    return value if wide else Float64(Float32(value))


@always_inline
def dm_square(x: Float64) -> Float64:
    """x^2, a rounding of its own: an Arm host would fuse a product with the sum it goes into, an x86-64 one would not."""
    return pinned_mul_f64(x, x)


@always_inline
def dm_size(re: Float64, im: Float64, wide: Bool) -> Float64:
    """|re + i im| in the kit's numbers."""
    if wide:
        return dv(ge_hypot(dw(re), dw(im)))
    return Float64(ge_hypot(Float32(re), Float32(im)))


def dm_numbers(mut kit: LinKit, values: List[Float64], rows: Int, cols: Int) raises -> Int:
    """Host numbers, a few a mode, as a matrix of the kit, each rounded to its width."""
    var m = kit.zeros(rows, cols)
    for i in range(rows * cols):  # small-loop(a few numbers a mode)
        kit.put(m, i, values[i])
    return m


def dm_matrix(mut kit: LinKit, words: List[Float32], rows: Int, cols: Int) raises -> Int:
    """Host words, a few a mode, as a matrix of the kit."""
    var m = kit.zeros(rows, cols)
    var p = kit.ptr(m)
    for i in range(rows * cols):  # small-loop(a few numbers a mode)
        p[unsafe_offset=i] = words[i]
    return m


def dm_words(mut kit: LinKit, m: Int) raises -> List[Float32]:
    """The words of a matrix of a few numbers a mode, home."""
    var view = kit.reshape(m, kit.r(m), kit.c(m))
    var p = kit.ptr(view)
    var words = List[Float32](capacity=kit.n(m))
    for i in range(kit.n(m)):  # small-loop(a few numbers a mode)
        words.append(p[unsafe_offset=i])
    return words^


def dm_lent(mut kit: LinKit, p: Planar) raises -> KitPair:
    """p on the kit as it stands, a real matrix or both parts: for the kits of a loop, which know whether it has an imaginary part
    without the word that `mx_lend` brings home to ask. The caller names p after the kit's last read."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if p.on_device():
            return KitPair(kit.lend(p.at(0), p.rows, p.cols), kit.lend(p.at(1), p.rows, p.cols) if p.is_complex() else -1)
    return KitPair(kit.borrow(Int(p.re.unsafe_ptr()), p.rows, p.cols),
                   kit.borrow(Int(p.im.unsafe_ptr()), p.rows, p.cols) if p.is_complex() else -1)


def dm_joined(mut kit: LinKit, var parts: List[KitPair], beside: Bool) raises -> KitPair:
    """One or more matrices under one another, or beside one another, in their order: pairs of neighbours are joined in rounds, so a
    matrix is copied once a round and not once for every one behind it."""
    while len(parts) > 1:  # driver-loop: over the rounds (log2 of the parts)
        var next = List[KitPair](capacity=(len(parts) + 1) // 2)
        for k in range(0, len(parts) - 1, 2):  # driver-loop: over the pairs of neighbours
            next.append(mx_beside(kit, parts[k], parts[k + 1]) if beside else mx_above(kit, parts[k], parts[k + 1]))
        if len(parts) % 2 == 1:
            next.append(parts[len(parts) - 1].copy())
        parts = next^
    return parts[0].copy()


def dm_pair_of(mut kit: LinKit, pairs: Int) raises -> KitPair:
    """The column of complex numbers whose (re, im) pairs are the rows of the kit matrix `pairs`."""
    var both = mx_cols(kit, KitPair(pairs, -1), 0, 1)
    var second = mx_cols(kit, KitPair(pairs, -1), 1, 2)
    return KitPair(both.re, second.re)


def dm_over(mut kit: LinKit, x: KitPair, by: Int) raises -> KitPair:
    """x's columns over the real row `by`; over a 0, 0."""
    return KitPair(kit.ew(OP_DIV, x.re, by), kit.ew(OP_DIV, x.im, by) if x.im >= 0 else -1)


def dm_by(mut kit: LinKit, x: KitPair, by: Int) raises -> KitPair:
    """x times the real row, column or matrix `by`, element by element."""
    return KitPair(kit.ew(OP_MUL, x.re, by), kit.ew(OP_MUL, x.im, by) if x.im >= 0 else -1)


def dm_each(mut kit: LinKit, x: KitPair, y: KitPair, conj_x: Bool = False) raises -> KitPair:
    """x o y (or conj(x) o y), element by element; y of x's shape, or a row or a column of it."""
    var re = kit.ew(OP_MUL, x.re, y.re)
    if x.im >= 0 and y.im >= 0:
        var cross = kit.ew(OP_MUL, x.im, y.im)
        re = kit.ew(OP_ADD if conj_x else OP_SUB, re, cross)
    if x.im < 0 and y.im < 0:
        return KitPair(re, -1)
    var im = -1
    if y.im >= 0:
        im = kit.ew(OP_MUL, x.re, y.im)
    if x.im >= 0:
        var other = kit.ew(OP_MUL, x.im, y.re)
        if im < 0:
            im = kit.ew(OP_SCALE, other, scalar=-1.0) if conj_x else other
        else:
            im = kit.ew(OP_SUB if conj_x else OP_ADD, im, other)
    return KitPair(re, im)


def dm_lifted(mut kit: LinKit, x: KitPair) raises -> KitPair:
    """x's real part above its imaginary one: what its real form (decomposition/planar_kit.mojo `mx_real_form`) is multiplied with."""
    var im = x.im if x.im >= 0 else kit.zeros(kit.r(x.re), kit.c(x.re))
    return KitPair(mx_over(kit, x.re, im), -1)


def dm_lowered(mut kit: LinKit, x: KitPair) raises -> KitPair:
    """The complex matrix whose parts lie one above the other in x (`dm_lifted`)."""
    var rows = kit.r(x.re) // 2
    return KitPair(mx_rows(kit, x.re, 0, rows), mx_rows(kit, x.re, rows, 2 * rows))


def dm_sums(mut kit: LinKit, x: KitPair, columns: Bool) raises -> KitPair:
    """The sums of x down its columns, or along its rows."""
    return KitPair(kit._sum(x.re, columns), kit._sum(x.im, columns) if x.im >= 0 else -1)


def dm_squares(mut kit: LinKit, x: KitPair) raises -> Int:
    """|x|^2, element by element."""
    var re = kit.ew(OP_SQ, x.re)
    return kit.ew(OP_ADD, re, kit.ew(OP_SQ, x.im)) if x.im >= 0 else re


def dm_lengths(mut kit: LinKit, x: KitPair) raises -> Int:
    """The lengths of x's columns, a row."""
    var squares = dm_squares(kit, x)
    return kit.ew(OP_SQRT, kit._sum(squares, True))


# ---------------------------------------------------------------- singular values


struct DmFactors(Movable):
    """X = u diag(s) v^H: u (m, k), s (1, k) descending, v (n, k), and s on the host."""
    var u: KitPair
    var s: Int
    var v: KitPair
    var values: List[Float64]

    def __init__(out self, var u: KitPair, s: Int, var v: KitPair, var values: List[Float64]):
        self.u = u^
        self.s = s
        self.v = v^
        self.values = values^

    def cut(mut self, mut kit: LinKit, k: Int) raises:
        """The first k of them."""
        if k == kit.c(self.s):
            return
        self.u = mx_cols(kit, self.u, 0, k)
        self.v = mx_cols(kit, self.v, 0, k)
        self.s = mx_cols(kit, KitPair(self.s, -1), 0, k).re


def dm_svd[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: KitPair, mut held: List[Planar]) raises -> DmFactors:
    """The thin decomposition of x, of a row and a column or more. Of a real x each column of u has its largest entry positive."""
    if kit.wide and x.im >= 0:
        raise Error("NotImplementedError: mojolearn.dmd: dtype='float64' takes real snapshots: the singular value decomposition of a complex "
            + "matrix works in float32 (leave dtype to its default)")
    var s = 0
    var vh = KitPair(-1, -1)
    var u = ip_svd[DEVICE](a, kit, x, s, vh, held)
    var v = mx_adjoint(kit, vh)
    if x.im < 0:
        var signs = kit.absmax_signs(u.re, True)
        u.re = kit.ew(OP_MUL, u.re, signs)
        v.re = kit.ew(OP_MUL, v.re, signs)
    var values = kit.numbers(s)
    return DmFactors(u^, s, v^, values^)


def dm_rank(values: List[Float64], svd_rank: Float64, rows: Int, cols: Int, who: String, wide: Bool = False) raises -> Int:
    """How many singular values are kept: 0, those above the optimal hard threshold of Gavish and Donoho (2014) for an unknown noise,
    omega(beta) median(s) with omega = 0.56 beta^3 - 0.95 beta^2 + 1.82 beta + 1.43 and beta the short side over the long one, one at
    least; between 0 and 1, the fewest whose squares are that part of all squares; a whole number, that many; -1, all. Never one at
    float32's rounding of the largest (wide: float64's)."""
    var count = len(values)
    if not isfinite(svd_rank) or (svd_rank < 0.0 and svd_rank != -1.0) or (svd_rank > 1.0 and svd_rank != Float64(Int(svd_rank))):
        raise dm_refused(who, "svd_rank is 0 (the optimal threshold), a part of the energy between 0 and 1, a whole number of modes, or "
            + "-1 (all of them); got " + String(svd_rank))
    var sound = 0
    var least = pinned_mul_f64(values[0], dm_floor(rows, cols, wide))
    while sound < count and Float64(values[sound]) > least:  # small-loop(the singular values)
        sound += 1
    if sound == 0:
        raise dm_refused(who, "the snapshots are zero: they have no modes")
    if svd_rank == -1.0:
        return sound
    if svd_rank >= 1.0:
        return min(Int(svd_rank), sound)
    var k = 0
    if svd_rank == 0.0:
        var beta = Float64(min(rows, cols)) / Float64(max(rows, cols))
        # (each product rounded by itself: an Arm host would fuse it with the sum, an x86-64 one would not)
        var square = pinned_mul_f64(pinned_mul_f64(0.56, beta) - 0.95, beta)
        var omega = pinned_mul_f64(square + 1.82, beta) + 1.43
        var half = count // 2
        var median = Float64(values[half])
        if count % 2 == 0:
            median = 0.5 * (median + Float64(values[half - 1]))
        while k < sound and Float64(values[k]) > omega * median:  # small-loop(the singular values)
            k += 1
        return max(k, 1)
    var total = 0.0
    for i in range(count):  # small-loop(the singular values)
        total += dm_square(values[i])
    var sum = 0.0
    while k < sound:  # small-loop(the singular values)
        sum += dm_square(values[k])
        k += 1
        if sum >= svd_rank * total:
            break
    return k


# ---------------------------------------------------------------- eigenvalues


struct DmEigen(Movable):
    """The eigenvalues of a small matrix, (re, im) pairs on the host, and its eigenvectors, the columns of w."""
    var values: List[Float64]
    var w: KitPair

    def __init__(out self, var values: List[Float64], var w: KitPair):
        self.values = values^
        self.w = w^


def _eigen_wide(mut kit: LinKit, x: KitPair, who: String) raises -> DmEigen:
    """`dm_eigen` of binary64 numbers: linalg.eig's answers, laid on the kit before its RESULT is freed."""
    if x.im >= 0:
        raise Error("NotImplementedError: mojolearn.dmd." + who + ": dtype='float64' takes real arrays: the eigenvalue iteration of a complex "
            + "matrix works in float32")
    var n = kit.r(x.re)
    var given = mx_keep(kit, x)
    var call = LibraryCall(String("linalg.eig"))
    call.array(String("a"), given.at(0), given.on_device(), [n, n], MEMBER_F64)
    call.setting(String("dtype"), SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("float64")))
    var handle = call.run()
    _ = len(given.re)  # read through its address by the call above
    try:
        var made = result_at(handle)
        var which: List[Int] = [library_field(handle, String("w")), library_field(handle, String("vr"))]
        var at = List[Int](capacity=2)
        for k in range(2):  # small-loop(the two answers)
            var there = made[].arrays[which[k]].on_device()
            at.append(made[].arrays[which[k]].device_word(0) if there else Int(made[].arrays[which[k]].data.unsafe_ptr()))
        var there = made[].arrays[which[0]].on_device()
        var values = kit.numbers(mx_on(kit, at[0], n, 2, there))
        var real = True
        for i in range(n):  # small-loop(the eigenvalues: linalg.eig's vectors are real where every one is)
            real = real and values[2 * i + 1] == 0.0
        if not real:
            return DmEigen(values^, mx_operand[True](kit, at[1], n, n, there))  # (its parts are words of the kit's own)
        var w = mx_on(kit, at[1], n, n, there)
        return DmEigen(values^, KitPair(w if there else kit.copy(w), -1))
    finally:
        verify_c_result_free(handle)


def dm_eigen[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: KitPair, who: String, mut held: List[Planar]) raises -> DmEigen:
    """The eigenvalues of the square matrix x, in the order of its Schur form, and unit eigenvectors (module note). A vector's phase is
    the algorithm's."""
    dm_finite(kit, x, who, String("the reduced operator"))
    if kit.wide:
        return _eigen_wide(kit, x, who)
    var n = kit.r(x.re)
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    if x.im < 0:
        var given = mx_keep(kit, x)
        mx_schur_of[DEVICE, False](a, given.at(0), given.on_device(), n, t, z)
        _ = len(given.re)  # read through its address by the run above
    else:
        var given = mx_keep(kit, x, whole=True)
        comptime if DEVICE:
            var pairs = mx_joined_there(a, given)
            mx_schur_of[DEVICE, True](a, Int(pairs.unsafe_ptr()), True, n, t, z)
            _ = pairs^  # read by the run, which has waited
        else:
            var pairs = mx_joined(a, given)
            mx_schur_of[DEVICE, True](a, Int(pairs.unsafe_ptr()), False, n, t, z)
            _ = len(pairs)  # read through its address by the run above
    var values = tw_diagonal[DEVICE](t)
    var most = Float32(0.0)
    for i in range(n):  # small-loop(the eigenvalues)
        most = max(most, ge_hypot(values[2 * i], values[2 * i + 1]))
    var one = kit.eye(n, n)
    var tk = mx_lend(kit, t)
    var diagonal = dm_by(kit, tk, one)
    var above = mx_ew(kit, OP_SUB, diagonal, tk)
    var less = mx_scaled(kit, diagonal, -1.0)
    var u = mx_keep(kit, above, whole=True)
    var right = mx_keep(kit, less, whole=True)
    _ = tw_run[TW_SYLVESTER, DEVICE](t, right, u, max(tf_mul(GE_EPS, most), GE_PIVOT_MIN))
    held.append(t^)
    held.append(z^)
    held.append(u^)
    var zk = mx_lend(kit, held[len(held) - 2])
    var uk = mx_lend(kit, held[len(held) - 1])
    var triangle = mx_ew(kit, OP_ADD, uk, KitPair(one, -1))
    var w = mx_mul(kit, zk, triangle)
    var lengths = dm_lengths(kit, w)
    var made = dm_over(kit, w, lengths)
    var numbers = List[Float64](capacity=2 * n)
    for i in range(2 * n):  # small-loop(the eigenvalues)
        numbers.append(Float64(values[i]))
    return DmEigen(numbers^, made^)


def dm_arranged(mut kit: LinKit, mut found: DmEigen, by_size: Bool) raises:
    """The modes in the ascending order of |w| (by_size), or of the real part and then the imaginary one; equal ones as they stand."""
    var n = len(found.values) // 2
    var order = List[Int](capacity=n)
    for i in range(n):  # small-loop(the modes, an insertion each)
        var at = i
        order.append(i)
        while at > 0 and _before(found.values, i, order[at - 1], by_size, kit.wide):
            order[at] = order[at - 1]
            at -= 1
        order[at] = i
    dm_taken(kit, found, order)


@always_inline
def _before(values: List[Float64], i: Int, j: Int, by_size: Bool, wide: Bool) -> Bool:
    if by_size:
        return dm_size(values[2 * i], values[2 * i + 1], wide) < dm_size(values[2 * j], values[2 * j + 1], wide)
    if values[2 * i] != values[2 * j]:
        return values[2 * i] < values[2 * j]
    return values[2 * i + 1] < values[2 * j + 1]


def dm_taken(mut kit: LinKit, mut found: DmEigen, order: List[Int]) raises:
    """The modes `order` names, one or more, in its order."""
    var values = List[Float64](capacity=2 * len(order))
    var places = List[Int32](capacity=len(order))
    for k in range(len(order)):  # small-loop(the modes)
        values.append(found.values[2 * order[k]])
        values.append(found.values[2 * order[k] + 1])
        places.append(Int32(order[k]))
    found.w = ip_columns(kit, found.w, places, 0, len(places))
    found.values = values^


# ---------------------------------------------------------------- amplitudes


def dm_least[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, modes: KitPair, x: KitPair, mut held: List[Planar]) raises -> KitPair:
    """The least squares solution b of modes b = x, the shortest one where the modes depend on each other to the rounding of the kit's
    numbers."""
    if kit.wide and modes.im >= 0:  # (module note: in the real form)
        return dm_lowered(kit, _least_of[DEVICE](a, kit, KitPair(mx_real_form(kit, modes), -1), dm_lifted(kit, x), held))
    return _least_of[DEVICE](a, kit, modes, x, held)


def _least_of[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, modes: KitPair, x: KitPair, mut held: List[Planar]) raises -> KitPair:
    var f = dm_svd[DEVICE](a, kit, modes, held)
    var most = f.values[0]
    if most == 0.0:
        return KitPair(kit.zeros(kit.c(modes.re), kit.c(x.re)), -1)
    var least = pinned_mul_f64(most, dm_floor(kit.r(modes.re), kit.c(modes.re), kit.wide))
    var k = 0
    while k < len(f.values) and f.values[k] > least:  # small-loop(the singular values)
        k += 1
    f.cut(kit, k)
    var inner = mx_mul(kit, f.u, x, hx=True)
    var column = kit.reshape(f.s, k, 1)
    var over = dm_over(kit, inner, column)
    return mx_mul(kit, f.v, over)


struct DmOptimal(Movable):
    """The quadratic form b^H p b - 2 Re q^H b of the amplitudes over all snapshots."""
    var p: KitPair
    var q: KitPair

    def __init__(out self, var p: KitPair, var q: KitPair):
        self.p = p^
        self.q = q^


def dm_form(mut kit: LinKit, modes: KitPair, powers: KitPair, x: KitPair) raises -> DmOptimal:
    """The form (module note) of modes (m, r), powers (r, T) and snapshots x (m, T)."""
    var gram = mx_mul(kit, modes, modes, hx=True)
    var past = mx_mul(kit, powers, powers, hy=True)
    var p = dm_each(kit, past, gram, conj_x=True)
    var seen = mx_mul(kit, modes, x, hx=True)
    var each = dm_each(kit, powers, seen, conj_x=True)
    var q = dm_sums(kit, each, False)
    return DmOptimal(p^, q^)


def dm_solved(mut kit: LinKit, form: DmOptimal, who: String) raises -> KitPair:
    """b with p b = q."""
    var singular = False
    var b = mx_solve(kit, form.p, form.q, singular)
    if singular:
        raise dm_refused(who, "two modes move alike in every snapshot, so their amplitudes are not determined: ask for fewer modes "
            + "(svd_rank)")
    return b^


struct DmPenalty(Copyable, Movable):
    """The settings of the penalized amplitudes, PyDMD's SpDMD."""
    var gamma: Float64
    var rho: Float64
    var absolute: Float64
    var relative: Float64
    var most: Int

    def __init__(out self, gamma: Float64, rho: Float64, absolute: Float64, relative: Float64, most: Int):
        self.gamma = gamma
        self.rho = rho
        self.absolute = absolute
        self.relative = relative
        self.most = most


def dm_sparse(a: MxIntPtr, mut home: LinKit, form: DmOptimal, ask: DmPenalty, who: String) raises -> List[Float64]:
    """The amplitudes, (re, im) pairs, that make |form| + gamma |b|_1 least, some exactly 0, then the others by least squares alone:

        b = (p + rho/2)^-1 (q + rho/2 (c - l / rho)),   c = shrink(b + l / rho, gamma / rho),   l = l + rho (b - c)

    until |b - c| and rho |c - c before| are within sqrt(r) absolute + relative times the sizes (Boyd et al. 2011, 3.3.1), looked at
    every DM_ADMM_LOOK steps and after the last. The steps between two looks have a kit of their own, given back at its end."""
    var r = home.r(form.p.re)
    var half = 0.5 * ask.rho
    var one = home.eye(r, r)
    var lifted = KitPair(home.ew(OP_ADD, form.p.re, home.ew(OP_SCALE, one, scalar=half)), form.p.im)
    var singular = False
    var inverse = mx_solve(home, lifted, KitPair(one, -1), singular)
    if singular:
        raise dm_refused(who, "the penalized amplitudes have no solution: take a larger rho")
    var inverse_kept = mx_keep(home, inverse)
    var q_kept = mx_keep(home, form.q)
    var none = KitPair(home.zeros(r, 1), -1)
    var c_kept = mx_keep(home, none)
    var u_kept = mx_keep(home, none)  # l / rho
    var step = 0
    while step < ask.most:  # driver-loop: over the looks, DM_ADMM_LOOK steps each
        var kit = _kit(a)
        kit.wide = home.wide
        try:
            var inv = dm_lent(kit, inverse_kept)
            var q = dm_lent(kit, q_kept)
            var c = dm_lent(kit, c_kept)
            var u = dm_lent(kit, u_kept)
            var b = c.copy()
            var before = c.copy()
            for _ in range(min(DM_ADMM_LOOK, ask.most - step)):  # driver-loop: over the steps
                var aim = mx_ew(kit, OP_SUB, c, u)
                var right = mx_ew(kit, OP_ADD, q, mx_scaled(kit, aim, half))
                b = mx_mul(kit, inv, right)
                var sum = mx_ew(kit, OP_ADD, b, u)
                before = c.copy()
                var size = kit.ew(OP_SQRT, dm_squares(kit, sum))
                var part = kit.ew(OP_DIV, kit.ew(OP_SOFT, size, scalar=ask.gamma / ask.rho), size)
                c = dm_by(kit, sum, part)
                u = mx_ew(kit, OP_SUB, sum, c)
                step += 1
            # the lengths the end is decided by, home together: |b - c|, |c - c before|, |b|, |c|, |u|
            var apart = dm_lengths(kit, mx_ew(kit, OP_SUB, b, c))
            var moved = dm_lengths(kit, mx_ew(kit, OP_SUB, c, before))
            var asked: List[Int] = [apart, moved]
            asked.append(dm_lengths(kit, b))
            asked.append(dm_lengths(kit, c))
            asked.append(dm_lengths(kit, u))
            var sizes = kit.numbers_of(asked)
            var room = ask.absolute * dsqrt64(Float64(r))
            if (sizes[0] <= room + ask.relative * max(sizes[2], sizes[3])
                    and ask.rho * sizes[1] <= room + ask.relative * ask.rho * sizes[4]):
                step = ask.most
            var c_next = mx_keep(kit, c)
            var u_next = mx_keep(kit, u)
            swap(c_kept, c_next)  # (the words lent above live to the kit's end)
            swap(u_kept, u_next)
            _ = c_next^
            _ = u_next^
        finally:
            kit.close()
    var kept = home.numbers(ip_pairs(home, dm_lent(home, c_kept)))  # (once, after the last look)
    _ = len(c_kept.re)  # lent to the kit that read it above
    _ = len(inverse_kept.re)  # lent to every kit above
    _ = len(q_kept.re)
    return _polished(home, form, kept, who)


def _polished(mut kit: LinKit, form: DmOptimal, kept: List[Float64], who: String) raises -> List[Float64]:
    """The least squares amplitudes of the modes whose penalized one is not 0; 0 for the others."""
    var r = len(kept) // 2
    var places = List[Int32]()
    for i in range(r):  # small-loop(the modes)
        if kept[2 * i] != 0.0 or kept[2 * i + 1] != 0.0:
            places.append(Int32(i))
    var made = List[Float64](length=2 * r, fill=0.0)
    var count = len(places)
    if count == 0:
        return made^
    var row = ip_index(kit, places, 0, count)
    var p_re = kit.take_cols_m(kit.take_rows(form.p.re, row), row, count)
    var p_im = kit.take_cols_m(kit.take_rows(form.p.im, row), row, count) if form.p.im >= 0 else -1
    var q_re = kit.take_rows(form.q.re, row)
    var q_im = kit.take_rows(form.q.im, row) if form.q.im >= 0 else -1
    var small = DmOptimal(KitPair(p_re, p_im), KitPair(q_re, q_im))
    var b = dm_solved(kit, small, who)
    var words = kit.numbers(ip_pairs(kit, b))
    for k in range(count):  # small-loop(the modes kept)
        made[2 * Int(places[k])] = words[2 * k]
        made[2 * Int(places[k]) + 1] = words[2 * k + 1]
    return made^


def dm_floor(rows: Int, cols: Int, wide: Bool = False) -> Float64:
    """What float32's rounding (wide: float64's) leaves of the largest singular value of a rows x cols matrix in the place of a 0, as a part of it: as many
    roundings as the matrix is long, LAPACK's and NumPy's line, where it is short. That line counts every rounding of a sum as falling one way:
    of a million rows it would take 12 percent of the largest for a 0. They fall both ways and add up as the root of their count (Higham and
    Mary 2019), here with a margin of 8, and no fewer than the short side's: 0.1 percent of a million rows. Up to 64 rows and columns the two
    lines are one."""
    var long = Float64(max(rows, cols))
    return (2.220446049250313e-16 if wide else Float64(GE_EPS)) * min(long, max(Float64(min(rows, cols)), 8.0 * dsqrt64(long)))
