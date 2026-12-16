# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GARCH's innovation words (lane new-finance, 2026-12-06): the codes of the fit words' tenth word, read by the
kernels (sequence/garch.mojo, sequence/fit_team.mojo), the executors (sequence/ops_impl.mojo `garch_impl`,
sequence/fit_team_impl.mojo `garch_team_impl`) and the RUN module (sequence/xseq_forecast_run.mojo). No import:
a module any of them can read without the kernels' closure."""

#: arch's `dist='normal'` (and 'gaussian')
comptime GARCH_DIST_NORMAL = 0
#: arch's `dist='t'` (and 'studentst'): the standardized Student-t, nu estimated
comptime GARCH_DIST_T = 1
