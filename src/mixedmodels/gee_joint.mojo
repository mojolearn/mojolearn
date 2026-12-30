# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Jacobian of a GEE fit's estimating equations at its answer, on the host column (lane w1116): one pass of
mixedmodels/gee_joint_words.mojo's leaf body over the groups, across the cores, the fit's fixed tree, then the one
closing body. The device column (mixedmodels/gee_joint_device.mojo) runs the same bodies in the same order. Reached
only by the operation MM_NATIVE_OP_GEE_JOINT, which the member calls at the first read of `score_jacobian`,
`score_residual` or `dep_params_held`; no fit comes here."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dw
from mixedmodels.common import F64P, MmLayout, mm_tasks, mm_leaf_count
from mixedmodels.gee import GeeData, gee_exposure_text
from mixedmodels.reads import mm_offset_host
from mixedmodels.wptr import mm_wptr, mm_sptr, mm_addr_w
from mixedmodels.gee_words import mmw_tree_fold_host
from mixedmodels.gee_joint_words import gee_joint_width, gee_joint_work, gee_joint_leaf_w, gee_joint_close_w


def gee_joint_host(y: F64P, x: F64P, offset: F64P, has_offset: Bool, exposure: F64P, has_exposure: Bool, n: Int,
                   p: Int, layout: MmLayout, family: Int, cov: Int, estimated: Bool, ddof: Int, beta: List[Float64],
                   alpha: Float64, dst: Int) raises:
    """`gee_joint_out(p)` float64 words into the caller's buffer at `dst` (gee_joint_words.mojo `gee_joint_close_w`:
    the Jacobian, the residual of the system, the held code, the estimator's value), at (beta, alpha). Raises
    (ValueError) when an exposure is not positive, as the fit."""
    var offw = List[Float64]()
    if mm_offset_host(offset, has_offset, exposure, has_exposure, n, offw):
        raise Error(gee_exposure_text())
    var off = F64P(unsafe_from_address=Int(offw.unsafe_ptr()))
    var d = GeeData(y, x, off, n, p, layout)
    var leaves = mm_leaf_count(d.groups)
    var width = gee_joint_width(p)
    var wsize = gee_joint_work(p)
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_wptr(parts)
    var wp = mm_wptr(work)
    var yp = mm_wptr(d.y)
    var xp = mm_wptr(d.x)
    var op = mm_wptr(d.off)
    var bp = mm_wptr(beta)
    var sp = mm_sptr(d.starts)
    var g_count = d.groups
    var aw = dw(alpha)
    var units = mm_tasks(leaves, d.n * p * p)
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm cov, imm aw, imm yp, imm xp, imm op,
                         imm p, imm bp, imm sp, imm pp, imm wp, imm width}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            gee_joint_leaf_w(leaf, g_count, family, cov, aw, yp, xp, op, p, sp, bp, wp, pp, width)

    host_parallelize(task, units)
    mmw_tree_fold_host(pp, leaves, width)
    gee_joint_close_w(pp, p, n, ddof, cov, layout.max_size, estimated, aw, mm_addr_w(dst))
    _ = len(work)
    _ = len(beta)
    _ = len(parts)
    _ = len(offw)
    _ = len(d.y)
    _ = len(d.x)
    _ = len(d.off)
    _ = len(d.starts)
