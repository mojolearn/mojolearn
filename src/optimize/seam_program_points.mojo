# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SOBOL' POINTS AND A SAVED PROGRAM'S VALUES, ASKED OF THE FAMILY THAT HAS THEM (lane w816, 2026-12-24).
scipy.stats.sobol_indices of a function (x_prep/stats_kde_entry.mojo) draws its points and has its program evaluated by
optimize/program_points.mojo, reached here ONCE EACH PER CALL, so the statistics units compile neither the sequence nor the
program evaluator.

In the single library the functions here are those calls. A split build stages
capi/split/front/optimize/seam_program_points.mojo over this file: the same names, one call each of the integrate unit
(capi/split/unit_integrate.mojo answers SEAM_SOBOL_POINTS, SEAM_PROGRAM_VALUES and SEAM_PROGRAM_OVER), which holds both already. The points and the
values are the caller's host words. Ids: core/seam_ids_u3.mojo."""
from optimize.program_over import program_over
from optimize.program_points import engine_points, program_values, sobol_points
from optimize.program_request import ProgramRequest


@always_inline
def seam_sobol_points(address: Int, n: Int, d: Int, seed: UInt64) raises:
    """`sobol_points` on the caller's words."""
    sobol_points(address, n, d, seed)


@always_inline
def seam_engine_points(address: Int, handle: Int, n: Int, d: Int, seed: UInt64) raises:
    """`engine_points` on the caller's words of this column, a device's own there (lane w1237: stats.sampling's quasi-random draws),
    once a call."""
    engine_points(address, handle, n, d, seed)


@always_inline
def seam_program_values(handle: Int, x: Int, rows: Int, d: Int, where: String, mut values: List[Float64]) raises -> Int:
    """`program_values` on the caller's words."""
    return program_values(handle, x, rows, d, where, values)


@always_inline
def seam_program_over(mut request: ProgramRequest) raises:
    """`program_over` of the caller's request (lane w864: scipy.ndimage's functions of a caller's function, image/
    ndi_program_entry.mojo), once a call."""
    program_over(request)
