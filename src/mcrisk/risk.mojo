# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Value at risk, expected shortfall and stress scenarios (lane nf-montecarlo, 2026-12-01).

THE DEFINITIONS (P&L sign: a gain is positive). For n scenarios of a portfolio's P&L and a confidence level c, the
tail holds the k = max(1, floor(n (1 - c) + 1e-9)) worst scenarios (k is computed ONCE, in float64, by the door on the
host: the same integer on every column; the 1e-9 absorbs the representation error of 1 - c, so n = 1000, c = 0.99
gives k = 10). Under the total order of the P&L words (mcrisk/arith.mojo `mc_key`):
    VaR = -x_(k)                                the k-th smallest P&L, negated (a loss)
    ES  = -(sum of the k smallest P&L) / k      (Acerbi and Tasche's discrete expected shortfall)
THE PINNED QUANTILE (the hazard row: the quantile picks another scenario when one word moves): x_(k) is the k-th
smallest word by key, found by the integer radix selection of mcrisk/reduce.mojo (exact, no float comparison chain
that a vendor could order differently). THE TIE RULE: the tail is the k smallest words; the words strictly below
x_(k) (`less` of them) are summed by the fixed-order tree, and x_(k) itself counts k - less times, so tied scenarios
at the quantile enter exactly as often as the tail has room for.

MONTE CARLO VALUE AT RISK: scenario i of a linear portfolio with weights w on m risk factors whose one-period change
is Normal(mu, Sigma) (or multivariate Student t with df degrees of freedom: the normal part scaled by
sqrt(df / W), W ~ chi-square(df) = 2 Gamma(df / 2)): P&L_i = w . mu + a . z_i (* sqrt(df / W_i)), a = L^T w and L the
Cholesky factor of Sigma. a and w . mu are computed ONCE per call on the host (`mcvar_prepare`, the Cholesky's
column order written out; a matrix that is not positive definite is refused); scenario i reads normals 0 .. m - 1
of (seed, MC_PURPOSE_SCENARIO, i) and its chi-square from (seed, MC_PURPOSE_MIX, i). The fold over the m factors is
ascending in j inside the unit (the parallel axis is the scenarios). The VaR and ES of the simulated P&L are then the
historical ones above.

STRESS SCENARIOS: P&L_s = sum_j positions_j shock_{s, j}, one unit per scenario, the fold ascending in j.
"""
from mcrisk.arith import FPtr, IPtr, UPtr, mc_m, mc_q, mc_a, mc_s, mc_sqrt, mc_unkey
from mcrisk.streams import McSeed, mc_normal_at, mc_normal_pair, MC_PURPOSE_SCENARIO, MC_PURPOSE_MIX
from mcrisk.sampling import mc_gamma
from checks.numerics import identical_mul64

comptime DIST_NORMAL = 0
comptime DIST_T = 1


def mc_tail_count(n: Int, confidence: Float64, where: String) raises -> Int:
    """k = max(1, floor(n (1 - confidence) + 1e-9)): the tail's scenario count, once, in float64 on the host (the door
    calls it; the oracle check checks/native_tests/oracle_mcrisk.mojo calls it too). An empty sample has no tail and is
    refused: k = 1 of n = 0 scenarios would select a word that does not exist (lane oracle-G7, 2026-12-04)."""
    if not (confidence > 0.0 and confidence < 1.0):
        raise Error("ValueError: " + where + ": confidence must be in (0, 1)")
    if n < 1:
        raise Error("ValueError: " + where + ": pnl has no scenario")
    # w95-census-c (2026-12-14): the product pinned before the + 1e-9 (census site mc_tail_count 1/0, every library)
    var k = Int(identical_mul64(Float64(n), 1.0 - confidence) + 1e-9)
    return k if k >= 1 else 1


@always_inline
def risk_finish_unit(state: UPtr, less: IPtr, tail: FPtr, tb: Int, k: Int, var_out: FPtr, es_out: FPtr, c: Int):
    """Column c: VaR and ES from the selected key, the count below it and the tree sum of the words below it."""
    var v = mc_unkey(state[unsafe_offset=2 * c])
    var count_at = Float32(k - Int(less[unsafe_offset=c]))
    var total = mc_a(tail[unsafe_offset=tb + c], mc_m(count_at, v))
    var_out[unsafe_offset=c] = -v
    es_out[unsafe_offset=c] = -mc_q(total, Float32(k))


def mcvar_prepare(w: FPtr, mu: FPtr, cov: FPtr, m: Int, mut a: List[Float32]) -> Tuple[Float32, Bool]:
    """a = L^T w (L the lower Cholesky factor of cov, row-major m x m) and w . mu, once per call on the host. Answers
    (w . mu, positive definite). The factor's entries are formed column by column, each sum ascending in its index."""
    var l = List[Float32](length=m * m, fill=Float32(0))
    for j in range(m):  # small-loop(the factor's columns: m <= the risk factor count, once per call)
        var d = cov[unsafe_offset=j * m + j]
        for p in range(j):  # small-loop(the column's earlier entries, ascending)
            d = mc_s(d, mc_m(l[j * m + p], l[j * m + p]))
        if not (d > Float32(0)):
            return (Float32(0), False)
        var djj = mc_sqrt(d)
        l[j * m + j] = djj
        for i in range(j + 1, m):  # small-loop(the column's rows below the diagonal)
            var s = cov[unsafe_offset=i * m + j]
            for p in range(j):  # small-loop(the row's earlier entries, ascending)
                s = mc_s(s, mc_m(l[i * m + p], l[j * m + p]))
            l[i * m + j] = mc_q(s, djj)
    for j in range(m):  # small-loop(a = L^T w, each entry ascending in the row index)
        var s = Float32(0)
        for i in range(j, m):  # small-loop(the column's rows)
            s = mc_a(s, mc_m(l[i * m + j], w[unsafe_offset=i]))
        a[j] = s
    var c0 = Float32(0)
    for j in range(m):  # small-loop(w . mu, ascending)
        c0 = mc_a(c0, mc_m(w[unsafe_offset=j], mu[unsafe_offset=j]))
    return (c0, True)


@always_inline
def scenario_unit(a: FPtr, m: Int, c0: Float32, dist: Int, df: Float32, seed: McSeed, pnl: FPtr, i: Int):
    """Scenario i's P&L (module docstring)."""
    var acc = Float32(0)
    for b in range(m // 2):  # the risk factors, ascending, two normals a block
        var zz = mc_normal_pair(seed, MC_PURPOSE_SCENARIO, i, b)
        acc = mc_a(acc, mc_m(a[unsafe_offset=2 * b], zz[0]))
        acc = mc_a(acc, mc_m(a[unsafe_offset=2 * b + 1], zz[1]))
    if (m & 1) != 0:
        acc = mc_a(acc, mc_m(a[unsafe_offset=m - 1], mc_normal_at(seed, MC_PURPOSE_SCENARIO, i, m - 1)))
    if dist == DIST_T:
        var w = mc_m(Float32(2), mc_gamma(seed, MC_PURPOSE_MIX, i, mc_m(Float32(0.5), df)))
        acc = mc_m(acc, mc_sqrt(mc_q(df, w)))
    pnl[unsafe_offset=i] = mc_a(c0, acc)


@always_inline
def stress_unit(pos: FPtr, shocks: FPtr, m: Int, dst: FPtr, s: Int):
    """Scenario s: sum_j positions_j shock_{s, j}, ascending in j."""
    var acc = Float32(0)
    for j in range(m):  # the positions, ascending
        acc = mc_a(acc, mc_m(pos[unsafe_offset=j], shocks[unsafe_offset=s * m + j]))
    dst[unsafe_offset=s] = acc
