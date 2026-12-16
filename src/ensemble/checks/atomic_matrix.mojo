# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Per-vendor ATOMIC WIDTH rows, for the bins cuML's histograms are made of.

NO CUML COUNTERPART. cuML needs no such table: CUDA gives it a 64-bit
integer `atomicAdd` and a `double` `atomicAdd` on every device it targets,
so `bins.cuh` simply uses them (`:31`, `:114-115`). This file exists because
that is not true of every GPU, and this repository's rule is that vendor
divergence lives in a table as a ROW, never as an inline `if apple`.

WHY IT IS HERE AND NOT IN `checks/kernel_matrix.mojo`. That file is the
repository-wide kernel matrix and is the right long-term home for these
rows. It is also being edited by other sessions right now, and file
convergence -- not delegation -- is what predicts integration pain here. So
these rows are scoped to `ensemble/` for this round and RECONCILING THEM
INTO `kernel_matrix.mojo` IS AN OPEN MERGE-TIME ITEM, recorded in
`archive/plans/ensemble/PLAN.md`. The column constants are IMPORTED from the kernel
matrix rather than restated, so the two files cannot drift on what a column
IS -- only on what it can do.

THE ROWS ARE MEASURED FOR APPLE AND TRANSCRIBED FOR THE REST, and the
difference is marked per row. `ensemble/checks/atomic_width_probe.mojo`
is the measurement.
"""

from checks.kernel_matrix import (
    COLUMN_AMD,
    COLUMN_AMD_RDNA,
    COLUMN_APPLE,
    COLUMN_BIT_IDENTICAL,
    COLUMN_INTEL,
    COLUMN_NVIDIA,
    COLUMN_QUALCOMM,
    COLUMN_SPEC_BASELINE,
    TARGET_COLUMN,
)


def column_has_64bit_int_atomics(column: Int) -> Bool:
    """Whether `atomicAdd` on a 64-bit integer exists at all.

    **THIS ROW DECIDES THE WIDTH OF EVERY HISTOGRAM COUNTER IN `ensemble/`.**
    cuML's `BinCountT` is `unsigned long long int` and its histogram
    increment is a 64-bit integer `atomicAdd` (`bins.cuh:14`, `:29-32`).

    - apple    **False. MEASURED, 2026-08-21**, and measured as a hard
               COMPILE error rather than a silent wrong answer:

                   error: Atomic operation is not supported for this type
                          on Apple GPU
                   error: failed to legalize operation 'pop.atomic.rmw'

               That is the good failure mode. A silent drop would have
               produced a small, plausible histogram.
    - nvidia   True. `atomicAdd(unsigned long long*)` is available from
               compute capability 1.2. TRANSCRIBED, not measured here.
    - amd      True. HIP provides `atomicAdd` on `unsigned long long`.
               TRANSCRIBED.
    - amd-rdna True. Same. TRANSCRIBED.
    - qualcomm/intel/spec-baseline: False, conservatively. OpenCL 1.2 core
               atomics are 32-bit; 64-bit atomics are the optional
               `cl_khr_int64_base_atomics` extension, and Vulkan's
               `shaderBufferInt64Atomics` is likewise a feature bit, not a
               guarantee. Assuming absence costs a width we do not need
               (see `bin_counter_is_exact_at_32_bits`); assuming presence
               would cost a compile failure on a device nobody here can
               test.

    BIT_IDENTICAL returns False: the identity column is the intersection,
    and a counter width that varies by vendor is the one thing a
    bit-identical histogram cannot have.
    """
    if column == COLUMN_NVIDIA:
        return True
    if column == COLUMN_AMD:
        return True
    if column == COLUMN_AMD_RDNA:
        return True
    return False


def column_has_float32_atomics(column: Int) -> Bool:
    """Whether `atomicAdd` on a `Float32` exists, in global memory.

    Needed only by the regression and weighted bins, whose accumulators are
    `double` in the reference (`bins.cuh:101`, `:114`) and cannot be that here.

    - apple    True. MEASURED. Note this row was recorded as FALSE in this
               repository for a while and the denial was WRONG -- it came
               from an import path read as missing hardware, with the docs
               agreeing. Probe, do not trust a denial.
    - nvidia   True (global; `atomicAdd(float*)` since compute 1.1).
    - amd / amd-rdna True.
    - others   Conservatively False.

    A float atomic being PRESENT does not make it usable for a histogram
    that has to be reproducible: float addition is not associative, so an
    order-independent result needs fixed point regardless. This row records
    availability, never permission.
    """
    if column == COLUMN_APPLE:
        return True
    if column == COLUMN_NVIDIA:
        return True
    if column == COLUMN_AMD:
        return True
    if column == COLUMN_AMD_RDNA:
        return True
    return False

