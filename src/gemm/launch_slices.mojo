# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HOW MANY CELLS OF A PRODUCT ONE LAUNCH TAKES (audit w970a, 2026-12-27). macOS ends a Metal command buffer that holds the
GPU for seconds; the cells after that keep what the buffer held, and the wait returns as if the launch had finished
(gemm/checks/gemm_lowbit.mojo LOWBIT_BOUNDED_LAUNCHES has the measurement). So on the Apple column a product with one
thread a cell is launched in slices of whole blocks, with a wait between two slices; every other column launches it once.
Which cells a launch covers moves no bit: a cell is one thread's work from its own row and column.

THE BOUNDS hold the work of a slice near the one the int8 flat plan was measured with (2^30 steps of about six scalar
operations): a decoded floating step is about forty operations, a software binary64 step about two hundred.

A leaf: one compile-time fact of the target. Once a product. No state."""
from core.accelerator_target import TARGET_HAS_APPLE_GPU

#: steps (one multiply-accumulate each) a slice holds at most, by what a step costs
comptime SLICE_STEPS_INTEGER = 1 << 30
comptime SLICE_STEPS_DECODED = 1 << 27
comptime SLICE_STEPS_SOFT_F64 = 1 << 25


@always_inline
def launch_slice_cells(cells: Int, k: Int, steps: Int, threads: Int) -> Int:
    """The cells of one launch of a product of `cells` cells of `k` steps: all of them, and on the Apple column whole
    blocks of `threads` cells holding at most `steps` steps (one block at least)."""
    comptime if TARGET_HAS_APPLE_GPU:
        return min(cells, max(steps // k // threads, 1) * threads)
    else:
        return cells
