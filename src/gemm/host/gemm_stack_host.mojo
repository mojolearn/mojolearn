# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A STACK OF MATRIX PRODUCTS on the host column (lane w705b, 2026-12-22): the linalg table's LIN_OP_GEMM_STACK, the host
twin of gemm/gemm_stack_device.mojo. Every product is gemm/host/gemm_host_rows.mojo `gemm_host_rows_into` (the pinned
GEMM's words: a cell depends on its row, its column and k alone), so the stack's words are the words of its products
taken one by one, whatever task computes them.

THE SPLIT: a product too small for two threads (`ghr_splits`, that file's rule) runs on one, so small products are the
units and the stack's products are split over the cores; a larger one splits itself, and the products follow one
another. State: none.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.nan_canon import NAN_CANON_ON, nan_canon_f32
from gemm.host.gemm_host_rows import GhrPtr, gemm_host_rows_into, ghr_splits, ghr_work
from gemm.stack_axes import STACK_AXIS_WORDS, stack_axes_count, stack_axes_words, stack_product_at


def gemm_stack_host_run(c: GhrPtr, a: GhrPtr, b: GhrPtr, m: Int, n: Int, k: Int, op: Int, axes: List[Int]) raises:
    """Every product of the stack (`axes`: gemm/stack_axes.mojo) into `c`, contiguous. The extents are positive and
    `op` is one of the contract's (the caller's checks)."""
    var count = stack_axes_count(axes)
    var words = stack_axes_words(axes)
    var lead = len(axes) // STACK_AXIS_WORDS
    var at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    if ghr_splits(m, n, k):
        for t in range(count):  # driver-loop: over products that each fill the cores
            var p = stack_product_at(t, lead, at)
            gemm_host_rows_into(a.unsafe_offset(p[0] * m * k), b.unsafe_offset(p[1] * n * k), c.unsafe_offset(t * m * n), op, m, n, k)
    else:
        var tasks = host_predict_task_count_work(count, count * ghr_work(m, n, k))
        var chunk = host_predict_chunk(count, tasks)

        def _products(task: Int) {imm a, imm b, imm c, imm op, imm m, imm n, imm k, imm at, imm lead, imm chunk, imm count}:
            for t in range(task * chunk, min((task + 1) * chunk, count)):  # one task's products
                var p = stack_product_at(t, lead, at)
                try:
                    gemm_host_rows_into(a.unsafe_offset(p[0] * m * k), b.unsafe_offset(p[1] * n * k), c.unsafe_offset(t * m * n), op, m, n, k)
                except:
                    pass  # it refuses an unknown op and a negative extent only: both refused before the split

        if tasks <= 1:
            _products(0)
        else:
            host_parallelize(_products, tasks)
    _ = len(words)  # read through `at` above
    comptime if NAN_CANON_ON:
        _ = nan_canon_f32(c, count * m * n)  # the pass the one-product entry makes (gemm/host/linalg_native.mojo)
