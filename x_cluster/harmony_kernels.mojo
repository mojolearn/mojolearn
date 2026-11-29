# SPDX-License-Identifier: Apache-2.0
"""Harmony's device kernels (lane sc-stats-1): one thread per cell of each body in x_cluster/harmony_bodies.mojo.
A sum over the cells is a part kernel (one thread per chunk and output word) and a fold kernel (one thread per
output word) over the same fixed chunks as the host column (`hm_parts`; lane sc-leftovers-2).
Only the GPU binding imports this file (x_cluster/device_ops.mojo `DeviceOps.hm_*` launch them)."""
from max.gpu import block_dim, block_idx, thread_idx
from x_cluster.bodies import FPtr, IPtr
from x_cluster.harmony_bodies import (
    hm_codes_cell, hm_rownorm_row, hm_count_part, hm_count_fold, hm_scale_row, hm_eo_part, hm_eo_fold,
    hm_block_eo_fold, hm_block_r_cell, hm_objective_row, hm_centroid_part, hm_centroid_fold, hm_ridge_a_part,
    hm_ridge_a_fold, hm_ridge_rhs_part, hm_ridge_rhs_fold, hm_chol_block, hm_solve_cell, hm_correct_cell,
    hm_reference_cell,
)


@always_inline
def _hm_tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def hm_codes_kernel(raw: IPtr, off: IPtr, n: Int32, c: Int32, dst: IPtr):
    var t = _hm_tid()
    if t < Int(n):
        hm_codes_cell(raw, off, Int(n), Int(c), dst, t)


def hm_rownorm_kernel(src: FPtr, dst: FPtr, n: Int32, d: Int32):
    var t = _hm_tid()
    if t < Int(n):
        hm_rownorm_row(src, dst, Int(d), t)


def hm_count_part_kernel(codes: IPtr, n: Int32, c: Int32, nb: Int32, np: Int32, parts: FPtr):
    var t = _hm_tid()
    if t < Int(np) * Int(nb):
        hm_count_part(codes, Int(n), Int(c), Int(nb), Int(np), parts, t)


def hm_count_fold_kernel(parts: FPtr, nb: Int32, np: Int32, dst: FPtr):
    var t = _hm_tid()
    if t < Int(nb):
        hm_count_fold(parts, Int(nb), Int(np), dst, t)


def hm_scale_kernel(dist: FPtr, n: Int32, k: Int32, sigma: Float32, dst: FPtr, normalize: Int32):
    var t = _hm_tid()
    if t < Int(n):
        hm_scale_row(dist, Int(k), sigma, dst, normalize != 0, t)


def hm_eo_part_kernel(
    r: FPtr, codes: IPtr, n: Int32, k: Int32, c: Int32, nb: Int32, a: Int64, c0: Int64, lo: Int32, hi: Int32,
    np: Int32, parts: FPtr,
):
    var t = _hm_tid()
    if t < Int(np) * Int(k) * Int(nb):
        hm_eo_part(r, codes, Int(n), Int(k), Int(c), Int(nb), Int(a), Int(c0), Int(lo), Int(hi), Int(np), parts, t)


def hm_eo_fold_kernel(parts: FPtr, pr: FPtr, k: Int32, nb: Int32, np: Int32, e: FPtr, o: FPtr):
    var t = _hm_tid()
    if t < Int(k) * Int(nb):
        hm_eo_fold(parts, pr, Int(k), Int(nb), Int(np), e, o, t)


def hm_block_eo_fold_kernel(
    parts: FPtr, pr: FPtr, k: Int32, nb: Int32, np: Int32, sign: Float32, e: FPtr, o: FPtr
):
    var t = _hm_tid()
    if t < Int(k) * Int(nb):
        hm_block_eo_fold(parts, pr, Int(k), Int(nb), Int(np), sign, e, o, t)


def hm_block_r_kernel(
    sd: FPtr, e: FPtr, o: FPtr, codes: IPtr, theta: FPtr, n: Int32, k: Int32, c: Int32, nb: Int32, a: Int64,
    c0: Int64, lo: Int32, hi: Int32, r: FPtr,
):
    var t = _hm_tid()
    if t < Int(hi) - Int(lo):
        hm_block_r_cell(sd, e, o, codes, theta, Int(n), Int(k), Int(c), Int(nb), Int(a), Int(c0), Int(lo), r, t)


def hm_objective_kernel(
    r: FPtr, dist: FPtr, e: FPtr, o: FPtr, codes: IPtr, theta: FPtr, n: Int32, k: Int32, c: Int32, nb: Int32,
    sigma: Float32, dst: FPtr,
):
    var t = _hm_tid()
    if t < Int(n):
        hm_objective_row(r, dist, e, o, codes, theta, Int(k), Int(c), Int(nb), sigma, dst, t)


def hm_centroid_part_kernel(r: FPtr, z: FPtr, n: Int32, k: Int32, d: Int32, np: Int32, parts: FPtr):
    var t = _hm_tid()
    if t < Int(np) * Int(k) * Int(d):
        hm_centroid_part(r, z, Int(n), Int(k), Int(d), Int(np), parts, t)


def hm_centroid_fold_kernel(parts: FPtr, k: Int32, d: Int32, np: Int32, y: FPtr):
    var t = _hm_tid()
    if t < Int(k) * Int(d):
        hm_centroid_fold(parts, Int(k), Int(d), Int(np), y, t)


def hm_ridge_a_part_kernel(r: FPtr, codes: IPtr, n: Int32, k: Int32, c: Int32, b1: Int32, np: Int32, parts: FPtr):
    # the design without reference values (REF False never reads its refc argument, here `codes`)
    var t = _hm_tid()
    if t < Int(np) * Int(k) * Int(b1) * Int(b1):
        hm_ridge_a_part[False](r, codes, codes, Int(n), Int(k), Int(c), Int(b1), Int(np), parts, t)


def hm_ridge_a_fold_kernel(parts: FPtr, lamb: FPtr, k: Int32, b1: Int32, np: Int32, am: FPtr):
    var t = _hm_tid()
    if t < Int(k) * Int(b1) * Int(b1):
        hm_ridge_a_fold(parts, lamb, Int(k), Int(b1), Int(np), am, t)


def hm_ridge_rhs_part_kernel(
    r: FPtr, z: FPtr, codes: IPtr, n: Int32, k: Int32, d: Int32, c: Int32, b1: Int32, np: Int32, parts: FPtr
):
    var t = _hm_tid()
    if t < Int(np) * Int(k) * Int(b1) * Int(d):
        hm_ridge_rhs_part[False](r, z, codes, codes, Int(n), Int(k), Int(d), Int(c), Int(b1), Int(np), parts, t)


def hm_ridge_rhs_fold_kernel(parts: FPtr, k: Int32, d: Int32, b1: Int32, np: Int32, rhs: FPtr):
    var t = _hm_tid()
    if t < Int(k) * Int(b1) * Int(d):
        hm_ridge_rhs_fold(parts, Int(k), Int(d), Int(b1), Int(np), rhs, t)


def hm_chol_kernel(am: FPtr, k: Int32, b1: Int32):
    var t = _hm_tid()
    if t < Int(k):
        hm_chol_block(am, Int(b1), t)


def hm_solve_kernel(am: FPtr, rhs: FPtr, k: Int32, b1: Int32, d: Int32, w: FPtr):
    var t = _hm_tid()
    if t < Int(k) * Int(d):
        hm_solve_cell(am, rhs, Int(b1), Int(d), w, t)


def hm_correct_kernel(z: FPtr, r: FPtr, w: FPtr, codes: IPtr, n: Int32, k: Int32, d: Int32, c: Int32, b1: Int32,
                      dst: FPtr):
    var t = _hm_tid()
    if t < Int(n) * Int(d):
        hm_correct_cell(z, r, w, codes, Int(k), Int(d), Int(c), Int(b1), dst, t)


def hm_reference_kernel(codes: IPtr, reflev: IPtr, n: Int32, c: Int32, moe: IPtr, refc: IPtr):
    # lane flowsom-1 (reference_values): launched only by a fit given reference values
    var t = _hm_tid()
    if t < Int(n):
        hm_reference_cell(codes, reflev, Int(n), Int(c), moe, refc, t)


# lane flowsom-1 (reference_values): the ridge parts of the design with reference values (the same bodies with REF
# True: a reference cell's intercept zeroed, the design codes `moe`); launched only by a fit given reference values
def hm_ridge_a_part_ref_kernel(
    r: FPtr, codes: IPtr, refc: IPtr, n: Int32, k: Int32, c: Int32, b1: Int32, np: Int32, parts: FPtr
):
    var t = _hm_tid()
    if t < Int(np) * Int(k) * Int(b1) * Int(b1):
        hm_ridge_a_part[True](r, codes, refc, Int(n), Int(k), Int(c), Int(b1), Int(np), parts, t)


def hm_ridge_rhs_part_ref_kernel(
    r: FPtr, z: FPtr, codes: IPtr, refc: IPtr, n: Int32, k: Int32, d: Int32, c: Int32, b1: Int32, np: Int32,
    parts: FPtr,
):
    var t = _hm_tid()
    if t < Int(np) * Int(k) * Int(b1) * Int(d):
        hm_ridge_rhs_part[True](r, z, codes, refc, Int(n), Int(k), Int(d), Int(c), Int(b1), Int(np), parts, t)
