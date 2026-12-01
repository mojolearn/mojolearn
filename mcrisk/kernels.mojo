# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device kernels of the Monte Carlo pricing and risk family (lane nf-montecarlo, 2026-12-01): one thread per
unit of mcrisk/units.mojo, mcrisk/reduce.mojo, mcrisk/paths.mojo, mcrisk/risk.mojo and mcrisk/copula.mojo. Every kernel
is a thin launch wrapper: the arithmetic is the unit body the host column also runs. No kernel calls another kernel
(AGENTS.md part 6). Only the GPU binding imports this file."""
from max.gpu import block_dim, block_idx, thread_idx
from mcrisk.arith import FPtr, IPtr, UPtr
from mcrisk.units import bs_unit, iv_unit
from mcrisk.reduce import (
    tree_level_unit, select_init_unit, select_hist_unit, select_merge_unit, select_pick_unit, select_tail_unit,
)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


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


def mc_tree_kernel(src: FPtr, sb: Int32, dst: FPtr, db: Int32, rows: Int32, cols: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        tree_level_unit(src, Int(sb), dst, Int(db), Int(rows), Int(cols), u)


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
