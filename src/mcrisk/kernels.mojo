# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device kernels of the Monte Carlo pricing and risk family (lane nf-montecarlo, 2026-12-01): one thread per
unit of mcrisk/units.mojo, mcrisk/reduce.mojo, mcrisk/paths.mojo, mcrisk/risk.mojo and mcrisk/copula.mojo. Every kernel
is a thin launch wrapper: the arithmetic is the unit body the host column also runs. No kernel calls another kernel
(AGENTS.md part 6). Only the GPU binding imports this file."""
from max.gpu import block_dim, block_idx, thread_idx
from mcrisk.arith import FPtr, IPtr, UPtr, LPtr
from mcrisk.units import bs_unit, iv_unit
from mcrisk.reduce import (
    tree_level_unit, select_init_unit, select_hist_unit, select_merge_unit, select_pick_unit, select_tail_unit,
)
from mcrisk.streams import McSeed
from mcrisk.paths import SdeParams, sde_params_of, sde_path_unit, sde_settings_unit
from mcrisk.pricing import (
    PriceParams, price_unit, lsm_path_unit, lsm_basis_unit, lsm_solve_unit, lsm_decide_unit, lsm_final_unit,
)
from mcrisk.risk import risk_finish_unit, scenario_unit, stress_unit
from mcrisk.copula import copula_rvs_unit, copula_density_unit, kt_count_unit, kt_chunk_unit, kt_total_unit
from mcrisk.kendall_merge import km_block_unit, km_load_unit, km_merge_unit, km_ties_unit, km_total_unit


from core.launch_words import launch_tid as _tid


def mc_bs_kernel(s: FPtr, k: FPtr, t: FPtr, r: FPtr, sig: FPtr, q: FPtr, cp: FPtr, dst: FPtr, n: Int32, what: Int32,
                 ss: Int32, sk: Int32, st: Int32, sr: Int32, ssig: Int32, sq: Int32, scp: Int32):
    var u = _tid()
    if u < Int(n):
        bs_unit(s, k, t, r, sig, q, cp, dst, Int(what), Int(ss), Int(sk), Int(st), Int(sr), Int(ssig), Int(sq),
                Int(scp), u)


def mc_iv_kernel(price: FPtr, s: FPtr, k: FPtr, t: FPtr, r: FPtr, q: FPtr, cp: FPtr, dst: FPtr, status: IPtr,
                 tol: Float32, maxiter: Int32, n: Int32, sp: Int32, ss: Int32, sk: Int32, st: Int32, sr: Int32,
                 sq: Int32, scp: Int32):
    var u = _tid()
    if u < Int(n):
        iv_unit(price, s, k, t, r, q, cp, dst, status, tol, Int(maxiter), Int(sp), Int(ss), Int(sk), Int(st), Int(sr),
                Int(sq), Int(scp), u)


def mc_tree_kernel(src: FPtr, scratch: FPtr, from_src: Int32, sb: Int32, db: Int32, rows: Int32, cols: Int32,
                   units: Int32):
    """One tree level into `scratch` at db, read from `src` (the first level) or from `scratch` at sb (the later
    ones). One pointer per buffer per launch: the scratch block is never passed twice (AGENTS.md part 6)."""
    var u = _tid()
    if u < Int(units):
        if from_src != Int32(0):
            tree_level_unit(src, 0, scratch, Int(db), Int(rows), Int(cols), u)
        else:
            tree_level_unit(scratch, Int(sb), scratch, Int(db), Int(rows), Int(cols), u)


def mc_select_init_kernel(state: UPtr, less: IPtr, kk: IPtr, k: Int32, cols: Int32):
    var c = _tid()
    if c < Int(cols):
        select_init_unit(state, less, kk, Int(k), c)


def mc_select_hist_kernel(x: FPtr, rows: Int32, cols: Int32, state: UPtr, hist: IPtr, shift: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        select_hist_unit(x, Int(rows), Int(cols), state, hist, Int(shift), u)


def mc_select_merge_kernel(hist: IPtr, rows: Int32, total: IPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        select_merge_unit(hist, Int(rows), total, u)


def mc_select_pick_kernel(total: IPtr, state: UPtr, less: IPtr, kk: IPtr, shift: Int32, cols: Int32):
    var c = _tid()
    if c < Int(cols):
        select_pick_unit(total, state, less, kk, Int(shift), c)


def mc_select_tail_kernel(x: FPtr, cols: Int32, state: UPtr, dst: FPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        select_tail_unit(x, Int(cols), state, dst, u)


def mc_copy_kernel(src: FPtr, sb: Int32, dst: FPtr, count: Int32):
    """dst[0:count] = src[sb:sb + count] (a tree's result row into a small buffer the host downloads)."""
    var i = _tid()
    if i < Int(count):
        dst[unsafe_offset=i] = src[unsafe_offset=Int(sb) + i]


# ---------------------------------------------------------------- SDE paths (mcrisk/paths.mojo)
def mc_sde_kernel(dst: FPtr, model: Int32, method: Int32, n_steps: Int32, x0: Float32, v0: Float32, mu: Float32,
                  sigma: Float32, kappa: Float32, theta: Float32, xi: Float32, rho: Float32, dt: Float32,
                  sqdt: Float32, rho_c: Float32, drift_x: Float32, vol_x: Float32, half_s2dt: Float32,
                  decay: Float32, ou_sd: Float32, seed_lo: UInt32, seed_hi: UInt32, n_paths: Int32):
    var p = _tid()
    if p < Int(n_paths):
        var prm = SdeParams(Int(model), Int(method), Int(n_steps), x0, v0, mu, sigma, kappa, theta, xi, rho, dt, sqdt,
                            rho_c, drift_x, vol_x, half_s2dt, decay, ou_sd)
        sde_path_unit(dst, prm, McSeed(seed_lo, seed_hi), p)


def mc_sde_settings_kernel(words: FPtr, model: Int32, method: Int32, n_steps: Int32, horizon: Int32):
    """The words of a run whose settings lie on the device, one thread, once a call."""
    if _tid() == 0:
        sde_settings_unit(words, Int(model), Int(method), Int(n_steps), horizon != Int32(0))


def mc_sde_there_kernel(dst: FPtr, words: FPtr, model: Int32, method: Int32, n_steps: Int32, seed_lo: UInt32,
                        seed_hi: UInt32, n_paths: Int32):
    """`mc_sde_kernel` with its parameters read from `mc_sde_settings_kernel`'s words."""
    var p = _tid()
    if p < Int(n_paths):
        var prm = sde_params_of(words, Int(model), Int(method), Int(n_steps))
        sde_path_unit(dst, prm, McSeed(seed_lo, seed_hi), p)


# ---------------------------------------------------------------- Monte Carlo prices (mcrisk/pricing.mojo)
@always_inline
def _price_params(kind: Int32, n_steps: Int32, antithetic: Int32, barrier_kind: Int32, cp: Float32, s0: Float32,
                  k: Float32, drift_x: Float32, vol_x: Float32, disc: Float32, barrier: Float32,
                  rebate: Float32) -> PriceParams:
    return PriceParams(Int(kind), Int(n_steps), antithetic != Int32(0), Int(barrier_kind), cp, s0, k, drift_x, vol_x,
                       disc, barrier, rebate)


def mc_price_kernel(y: FPtr, kind: Int32, n_steps: Int32, antithetic: Int32, barrier_kind: Int32, cp: Float32,
                    s0: Float32, k: Float32, drift_x: Float32, vol_x: Float32, disc: Float32, barrier: Float32,
                    rebate: Float32, seed_lo: UInt32, seed_hi: UInt32, units: Int32):
    var u = _tid()
    if u < Int(units):
        var prm = _price_params(kind, n_steps, antithetic, barrier_kind, cp, s0, k, drift_x, vol_x, disc, barrier,
                                rebate)
        price_unit(prm, McSeed(seed_lo, seed_hi), y, u)


def mc_lsm_path_kernel(spath: FPtr, cash: FPtr, tau: IPtr, n_steps: Int32, antithetic: Int32, cp: Float32,
                       s0: Float32, k: Float32, drift_x: Float32, vol_x: Float32, seed_lo: UInt32, seed_hi: UInt32,
                       units: Int32):
    """One path a thread; of antithetic paths one pair, whose normals are the same."""
    var u = _tid()
    if u < Int(units):
        var prm = _price_params(Int32(0), n_steps, antithetic, Int32(0), cp, s0, k, drift_x, vol_x, Float32(1),
                                Float32(0), Float32(0))
        lsm_path_unit(prm, McSeed(seed_lo, seed_hi), spath, cash, tau, u)


def mc_lsm_basis_kernel(spath: FPtr, cash: FPtr, tau: IPtr, disc: FPtr, rows: FPtr, n_steps: Int32, cp: Float32,
                        k: Float32, date: Int32, n_paths: Int32):
    var p = _tid()
    if p < Int(n_paths):
        var prm = _price_params(Int32(0), n_steps, Int32(0), Int32(0), cp, Float32(0), k, Float32(0), Float32(0),
                                Float32(1), Float32(0), Float32(0))
        lsm_basis_unit(prm, spath, cash, tau, disc, rows, Int(date), p)


def mc_lsm_solve_kernel(sums: FPtr, sb: Int32, beta: FPtr):
    if _tid() == 0:
        lsm_solve_unit(sums, Int(sb), beta)


def mc_lsm_decide_kernel(spath: FPtr, cash: FPtr, tau: IPtr, beta: FPtr, n_steps: Int32, cp: Float32, k: Float32,
                         date: Int32, n_paths: Int32):
    var p = _tid()
    if p < Int(n_paths):
        var prm = _price_params(Int32(0), n_steps, Int32(0), Int32(0), cp, Float32(0), k, Float32(0), Float32(0),
                                Float32(1), Float32(0), Float32(0))
        lsm_decide_unit(prm, spath, cash, tau, beta, Int(date), p)


def mc_lsm_final_kernel(cash: FPtr, tau: IPtr, disc: FPtr, y: FPtr, antithetic: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        var prm = _price_params(Int32(0), Int32(1), antithetic, Int32(0), Float32(1), Float32(0), Float32(0),
                                Float32(0), Float32(0), Float32(1), Float32(0), Float32(0))
        lsm_final_unit(prm, cash, tau, disc, y, u)


# ---------------------------------------------------------------- value at risk and stress (mcrisk/risk.mojo)
def mc_risk_finish_kernel(state: UPtr, less: IPtr, tail: FPtr, tb: Int32, k: Int32, var_out: FPtr, es_out: FPtr,
                          cols: Int32):
    var c = _tid()
    if c < Int(cols):
        risk_finish_unit(state, less, tail, Int(tb), Int(k), var_out, es_out, c)


def mc_scenario_kernel(a: FPtr, m: Int32, c0: Float32, dist: Int32, df: Float32, seed_lo: UInt32, seed_hi: UInt32,
                       pnl: FPtr, n: Int32):
    var i = _tid()
    if i < Int(n):
        scenario_unit(a, Int(m), c0, Int(dist), df, McSeed(seed_lo, seed_hi), pnl, i)


def mc_stress_kernel(pos: FPtr, shocks: FPtr, m: Int32, dst: FPtr, s: Int32):
    var u = _tid()
    if u < Int(s):
        stress_unit(pos, shocks, Int(m), dst, u)


# ---------------------------------------------------------------- copulas (mcrisk/copula.mojo)
def mc_cop_rvs_kernel(family: Int32, d: Int32, prm: FPtr, seed_lo: UInt32, seed_hi: UInt32, dst: FPtr, n: Int32):
    var i = _tid()
    if i < Int(n):
        copula_rvs_unit(Int(family), Int(d), prm, McSeed(seed_lo, seed_hi), dst, i)


def mc_cop_density_kernel(family: Int32, task: Int32, d: Int32, prm: FPtr, data: FPtr, work: FPtr, dst: FPtr,
                          n: Int32):
    var i = _tid()
    if i < Int(n):
        copula_density_unit(Int(family), Int(task), Int(d), prm, data, work, dst, i)


def mc_kt_count_kernel(data: FPtr, n: Int32, d: Int32, counts: IPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        kt_count_unit(data, Int(n), Int(d), counts, u)


def mc_kt_chunk_kernel(counts: IPtr, n: Int32, partial: LPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        kt_chunk_unit(counts, Int(n), partial, u)


def mc_kt_total_kernel(partial: LPtr, n: Int32, total: LPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        kt_total_unit(partial, Int(n), total, u)


# Kendall's counts by merging (mcrisk/kendall_merge.mojo): launched with MCRISK_KENDALL_MERGED alone


def mc_km_load_kernel(data: FPtr, n: Int32, d: Int32, rows: FPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        km_load_unit(data, Int(n), Int(d), rows, u)


def mc_km_block_kernel[BY_B: Bool](src: FPtr, dst: FPtr, n: Int32, sums: LPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        km_block_unit[BY_B](src, dst, Int(n), sums, u)


def mc_km_merge_kernel[BY_B: Bool](src: FPtr, dst: FPtr, n: Int32, w: Int32, sums: LPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        km_merge_unit[BY_B](src, dst, Int(n), Int(w), sums, u)


def mc_km_ties_kernel[WHAT: Int](rows: FPtr, n: Int32, sums: LPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        km_ties_unit[WHAT](rows, Int(n), sums, u)


def mc_km_total_kernel(sums: LPtr, n: Int32, total: LPtr, units: Int32):
    var u = _tid()
    if u < Int(units):
        km_total_unit(sums, Int(n), total, u)
