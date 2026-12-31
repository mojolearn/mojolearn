# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WITH CONTROL (lane w1293, 2026-12-31): y = A x + B u from the snapshots X, the ones after them Y and the inputs I, a column a time
(Proctor, Brunton and Kutz 2016). B known: the fit of X and Y - B I. Else [A, B] = Y V S^-1 U^H with [X; I] = U S V^H to
svd_rank_omega, U1 its rows of X and U2 those of I; in the basis Q of Y's leading left singular vectors A~ = Q^H (Y V S^-1) U1^H Q,
B = Q Q^H (Y V S^-1) U2^H, and the modes are (Y V S^-1) U1^H Q w.

THE RESPONSE to inputs from a first snapshot x0 is x_(k+1) = Phi diag(w) Phi^+ x_k + B u_k. In z_k = Phi^+ x_k every mode moves by
itself, z_(k+1) = w z_k + (Phi^+ B u)_k (dmd/cells.mojo `dm_scan`: a thread a mode), and x_(k+1) = Phi (w z_k) + B u_k is one product.
CARE: once a call. No state."""
from decomposition.planar_kit import KitPair, MxIntPtr, mx_above, mx_beside, mx_cols, mx_ew, mx_mul, mx_rows
from decomposition.tri_wave_run import Planar
from dmd.cells import dm_scan
from dmd.fit import DM_AS_FOUND, DM_BY_SIZE, DmAsk, DmModes, dm_amplitudes, dm_fit, dm_projected
from dmd.steps import dm_arranged, dm_each, dm_eigen, dm_finite, dm_least, dm_over, dm_pair_of, dm_pairs_of, dm_rank, dm_svd
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_SUB


def _rows_of(mut kit: LinKit, x: KitPair, start: Int, stop: Int) raises -> KitPair:
    return KitPair(mx_rows(kit, x.re, start, stop), mx_rows(kit, x.im, start, stop) if x.im >= 0 else -1)


def dm_forced_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, snapshots: KitPair, inputs: KitPair, known: KitPair, ask: DmAsk,
                                omega_rank: Float64, mut b: KitPair, mut held: List[Planar]) raises -> DmModes:
    """snapshots (m, n), inputs (p, n - 1), known (m, p) or absent (`re` below 0); b: the matrix B, the one given or found."""
    var m = kit.r(snapshots.re)
    var n = kit.c(snapshots.re)
    var p = kit.r(inputs.re)
    var x = mx_cols(kit, snapshots, 0, n - 1)
    var y = mx_cols(kit, snapshots, 1, n)
    if known.re >= 0:
        b = known.copy()
        var pushed = mx_mul(kit, known, inputs)
        return dm_fit[DEVICE](a, kit, x, mx_ew(kit, OP_SUB, y, pushed), ask, held)
    dm_projected[DEVICE](a, kit, x, y, ask.tlsq_rank, ask.who, held)
    var both = mx_above(kit, x, inputs)
    var f = dm_svd[DEVICE](a, kit, both, held)
    f.cut(kit, dm_rank(f.values, omega_rank, m + p, n - 1, ask.who))
    var q = dm_svd[DEVICE](a, kit, y, held)
    q.cut(kit, dm_rank(q.values, ask.svd_rank, m, n - 1, ask.who))
    var wide = dm_over(kit, mx_mul(kit, y, f.v), f.s)
    var one = _rows_of(kit, f.u, 0, m)
    var two = _rows_of(kit, f.u, m, m + p)
    var seen = mx_mul(kit, one, q.u, hx=True)
    var short = mx_mul(kit, q.u, wide, hx=True)
    var operator = mx_mul(kit, short, seen)
    var small = mx_mul(kit, short, two, hy=True)
    b = mx_mul(kit, q.u, small)
    var found = dm_eigen[DEVICE](a, kit, operator, ask.who, held)
    if ask.order != DM_AS_FOUND:
        dm_arranged(kit, found, ask.order == DM_BY_SIZE)
    var modes = mx_mul(kit, wide, mx_mul(kit, seen, found.w))
    dm_finite(kit, modes, ask.who, String("a mode"))
    var amplitudes = dm_amplitudes[DEVICE](a, kit, modes, found.values, snapshots, ask, held)
    return DmModes(modes^, found.values.copy(), amplitudes^)


def dm_forced_response[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, modes: KitPair, eigs: Int, b: KitPair, start: KitPair,
                                     inputs: KitPair, mut held: List[Planar]) raises -> KitPair:
    """The snapshots (m, T + 1) from `start` (m, 1) under the inputs (p, T), T >= 1; eigs (r, 2)."""
    var pushed = mx_mul(kit, b, inputs)
    var right = mx_beside(kit, start, pushed)
    var inside = dm_least[DEVICE](a, kit, modes, right, held)
    var t = kit.c(inputs.re)
    var first = dm_pairs_of(kit, mx_cols(kit, inside, 0, 1))
    var forcing = mx_cols(kit, inside, 1, t + 1)
    var z = dm_scan[DEVICE](kit, eigs, first, forcing, held)
    var moved = dm_each(kit, z, dm_pair_of(kit, eigs))
    var next = mx_ew(kit, OP_ADD, mx_mul(kit, modes, moved), pushed)
    return mx_beside(kit, start, next)
