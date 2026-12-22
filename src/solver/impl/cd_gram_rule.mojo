# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The shape rule of the IDENTICAL Gram coordinate descent (lane/fam-linear,
2026-10-04), in a file with no device import so the device solver
(`solver/impl/cd.mojo` CD_IDN_GRAM) and the host column
(`solver/host/cd_oracle.mojo`, `bindings/_mojolearn_solver_host.mojo`) read
ONE rule: both take the Gram sweeps for the same fits, or neither does.

The default serves the fits where the Gram's build plus sweeps is no more
work than the row sweeps over CD_IDN_GRAM_PAYBACK sweeps
(`cd_idn_gram_cost_ok`, up to the kernel ceiling 256).
"""

# TOMBSTONE: MOJOLEARN_CD_IDN_GRAM_OFF, MOJOLEARN_CD_IDN_GRAM_COST_RULE_OFF (old paths, no A/B recorded),
# MOJOLEARN_CD_IDN_GRAM_COLS_128, MOJOLEARN_CD_IDN_GRAM_COLS_256, MOJOLEARN_CD_IDN_GRAM_WIDE (opt-in arms, no A/B
# recorded) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at 72da417819.
# The umbrella term MOJOLEARN_IDN_ALL_OFF goes with them here (owner lane names it).
# Restore: git apply experiments/removed/MOJOLEARN_CD_IDN_GRAM_OFF.patch (one patch per define, same hunks).
comptime CD_IDN_GRAM_ON = True


#: lane/no-bench-tuning-2 (2026-10-04): the 64-column default was a guess.
#: The default is now a work rule in (rows, cols), up to the kernel ceiling
#: 256: the Gram costs one build of n_rows * n_cols^2 / 2 products (the
#: symmetric half) plus n_cols^2 per sweep; a row sweep costs 2 * n_rows *
#: n_cols (the dot and the residual update per coordinate). The Gram is taken
#: when it is no more work over CD_IDN_GRAM_PAYBACK sweeps:
#:   n_rows n_cols^2 / 2 + T n_cols^2 <= 2 T n_rows n_cols
#:   <=>  n_cols (n_rows + 2T) <= 4 T n_rows,
#: plus the existing n_rows >= 4 n_cols (a tall system) and n_cols <= 256.
#: T = 64 sweeps (a fit that converges sooner pays a build it did not need;
#: one that runs longer saves more). The bound approaches 4T = 256 for tall
#: data and shrinks for short data (n_rows 1024: n_cols <= 227; n_rows 400:
#: n_cols <= 100 by tallness, 193 by work). Bits move for
#: the fits whose route flips (n_cols 65..255 on tall data), on the device and
#: the host column together: both read this function.
comptime CD_IDN_GRAM_PAYBACK = 64
comptime CD_IDN_GRAM_KERNEL_MAX_COLS = 256


def cd_idn_gram_cost_ok(n_rows: Int, n_cols: Int) -> Bool:
    """The work rule above (no define read: the checks call it directly)."""
    if n_cols < 1 or n_cols > CD_IDN_GRAM_KERNEL_MAX_COLS or n_rows < 4 * n_cols:
        return False
    var t = CD_IDN_GRAM_PAYBACK
    return n_cols * (n_rows + 2 * t) <= 4 * t * n_rows


def cd_idn_gram_shape(n_rows: Int, n_cols: Int, precompute: Bool = False) -> Bool:
    """True when the fit takes the Gram sweeps. `precompute` (lane w643b: scikit-learn's precompute=True, the
    Gram-matrix coordinate descent `enet_coordinate_descent_gram`) takes them for every design the kernel holds
    (1 to CD_IDN_GRAM_KERNEL_MAX_COLS columns), whatever the work rule says; a wider design keeps the row sweeps,
    which give the same answer to rounding. False (the default) leaves the choice to the work rule, as before.
    One call per fit, on both columns."""
    if precompute:
        return n_cols >= 1 and n_cols <= CD_IDN_GRAM_KERNEL_MAX_COLS
    return cd_idn_gram_cost_ok(n_rows, n_cols)
