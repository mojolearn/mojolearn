# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GARCH's innovation words (lane new-finance, 2026-12-06): the codes of the fit words' tenth word, read by the
kernels (sequence/garch.mojo, sequence/fit_team.mojo), the executors (sequence/garch_spec.mojo, read by
sequence/ops_impl.mojo `garch_impl` and sequence/fit_team_impl.mojo `garch_team_impl`) and the RUN module
(tsa/xseq_forecast_x_run.mojo). No import: a module any of them can read without the kernels' closure."""

#: arch's `dist='normal'` (and 'gaussian')
comptime GARCH_DIST_NORMAL = 0
#: arch's `dist='t'` (and 'studentst'): the standardized Student-t, nu estimated
comptime GARCH_DIST_T = 1
#: arch's `dist='skewt'` (and 'skewstudent'): Hansen's standardized skewed t, eta and lambda estimated
comptime GARCH_DIST_SKEWT = 2
#: arch's `dist='ged'` (and 'generalized error'): the standardized generalized error density, nu estimated
comptime GARCH_DIST_GED = 3
comptime GARCH_DIST_COUNT = 4

#: the most coordinates of a fit's search: the plain form's rows, and the general form's (a power, a regression mean)
comptime GARCH_NP_PLAIN = 8
comptime GARCH_NP_GENERAL = 16


@always_inline
def garch_dist_shapes(dist: Int) -> Int:
    """The shape parameters a density estimates, the last columns of params_ in arch's order."""
    if dist == GARCH_DIST_NORMAL:
        return 0
    return 2 if dist == GARCH_DIST_SKEWT else 1
