# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What a caller of the matrix exponential reads: the largest order of the per-pair action, the status word's values
and expm_multiply's time grid. `linalg.expm` and `linalg.expm_multiply` (gemm/linalg_fn_entry.mojo, compiled into the
decomposition library) need these and nothing else of the package's codes and data passes.

WHY A MODULE OF ITS OWN (lane w814, 2026-12-24): the constants were in pkpd/codes.mojo and the grid in
pkpd/door_run.mojo, so an edit to a dosing code or to the record packing rebuilt the decomposition library. Moved here
unchanged. A leaf: it imports checks/numerics.mojo only; pkpd/codes.mojo takes PK_NMAX from here.
"""
from checks.numerics import identical_mul64

#: Largest state count of a subject (compartments plus response states). Cost reasoning: the per-subject workspace
#: grows with n^2 (the BDF Newton matrix, the Pade products) and one thread integrates one subject, so the cap keeps a
#: subject's workspace in the tens of kilobytes; pharmacometric systems (depot, transit chain, central, peripherals,
#: response, target, complex) fit well inside it.
comptime PK_NMAX = 16

# the matrix exponential's status (pkpd/expm_bodies.mojo)
comptime PK_EXPM_OK = 0
comptime PK_EXPM_SINGULAR = 1
comptime PK_EXPM_NONFINITE = 2


def pk_time_grid(t0: Float64, t1: Float64, m: Int, ep: Bool) -> List[Float32]:
    """expm_multiply's SciPy grid (start, stop, num, endpoint): m float32 times t0 + k step (the door's loop)."""
    var times = List[Float32]()
    var div = Float64(m - 1) if ep else Float64(m)
    var step = (t1 - t0) / div if div > 0.0 else 0.0
    for k in range(m):  # small-loop(times: the requested grid, num points)
        # the pinned product (contraction census, lane w95-census-a: pk_time_grid 1/0 on every library): NumPy's
        # `start + k * step`, a rounded product then the add on every column
        times.append(Float32(t0 + identical_mul64(Float64(k), step)))
    return times^
