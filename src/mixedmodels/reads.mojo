# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the rows' fixed linear-predictor part and of the result reads (GPU-gap round, lane cov-nf-b,
2026-12-01): mixedmodels/reads_words.mojo's bodies on the host cores (rows across the cores, the flag count by leaves
of MMW_ROWS_PER_LEAF rows then the fixed tree). The device column is mixedmodels/reads_device.mojo. No module state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import D64_ZERO, dw
from mixedmodels.common import F64P, mm_tasks
from mixedmodels.wptr import mm_wptr
from mixedmodels.gee_words import WP, mmw_tree_fold_host
from mixedmodels.wptr import mm_addr_w
from mixedmodels.reads_words import (
    mm_offset_row_w, mm_count_leaf_w, mm_count_leaves, mm_predict_row_w, mm_conf_int_w,
)


def mm_offset_host(offset: F64P, has_offset: Bool, exposure: F64P, has_exposure: Bool, n: Int,
                   mut off: List[Float64]) -> Bool:
    """off[i] = offset + log(exposure) of every row (across the cores); True when a row's word is not finite (the
    caller refuses a non-positive exposure)."""
    off = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var flags = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var dp = mm_wptr(off)
    var fp = mm_wptr(flags)
    var ow = mm_addr_w(Int(offset))
    var ew = mm_addr_w(Int(exposure))
    var units = mm_tasks(n, n)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm chunk, imm n, imm ow, imm has_offset, imm ew, imm has_exposure, imm dp, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            mm_offset_row_w(i, ow, has_offset, ew, has_exposure, dp, fp)

    host_parallelize(rows, units)
    var leaves = mm_count_leaves(n)
    var parts = List[Float64](length=leaves, fill=0.0)
    var pp = mm_wptr(parts)
    var lunits = mm_tasks(leaves, n)
    var lchunk = host_predict_chunk(leaves, lunits)

    def count(unit: Int) {imm lchunk, imm leaves, imm n, imm fp, imm pp}:
        for leaf in range(unit * lchunk, min((unit + 1) * lchunk, leaves)):  # this task's row leaves
            mm_count_leaf_w(leaf, n, fp, pp)

    host_parallelize(count, lunits)
    mmw_tree_fold_host(pp, leaves, 1)
    var bad = has_exposure and pp[unsafe_offset=0] != D64_ZERO
    _ = len(flags)
    _ = len(parts)
    return bad


def mm_predict_host(x: F64P, off: List[Float64], n: Int, p: Int, beta: List[Float64], family: Int) -> List[Float64]:
    """mu_i = g^-1(x_i . beta + off_i) of every row (across the cores)."""
    var out = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var mp = mm_wptr(out)
    var xw = mm_addr_w(Int(x))
    var ow = mm_wptr(off)
    var bp = mm_wptr(beta)
    var units = mm_tasks(n, n * p)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm chunk, imm n, imm family, imm xw, imm ow, imm p, imm bp, imm mp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            mm_predict_row_w(i, family, xw, ow, p, bp, mp)

    host_parallelize(rows, units)
    _ = len(off)
    _ = len(beta)
    return out^


def mm_conf_int_host(params: F64P, bse: F64P, p: Int, z: Float64) -> List[Float64]:
    """The (p, 2) intervals params -/+ z bse (p words: one loop over the coefficients)."""
    var out = List[Float64](length=2 * p if p > 0 else 1, fill=0.0)
    var dp = mm_wptr(out)
    var pw = mm_addr_w(Int(params))
    var sw = mm_addr_w(Int(bse))
    var zw = dw(z)
    for k in range(p):  # small-loop(coefficients)
        mm_conf_int_w(k, zw, pw, sw, dp)
    return out^
