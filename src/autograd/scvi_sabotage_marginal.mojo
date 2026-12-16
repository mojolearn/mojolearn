# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# The sabotage switches of get_marginal_ll's arms (lane ref-gaps-1, 2026-11-29; tools/identity_lanes/coverage_sabotage.tsv,
# coverage-autograd-scvi_marginal_{gpu,cpu}). Off in every build; each arm's patch switches one on. The plain name
# faults the device executor only, _HOST the host executor only (autograd/scvi_sabotage.mojo's rule; a file of its
# own so that file's end-anchored patches keep applying). Lane neural-scvi catches them:
#   MARGINAL: get_marginal_ll's log weights lose their -log(n_mc_samples) shift (autograd/scvi_model.mojo
#       _ScviGraph.log_weight), so every estimate rises by log(n_mc_samples).
from std.sys.compile import is_defined

comptime SCVI_SABOTAGE_MARGINAL = is_defined["MOJOLEARN_SCVI_SABOTAGE_MARGINAL"]()
comptime SCVI_SABOTAGE_MARGINAL_HOST = is_defined["MOJOLEARN_SCVI_SABOTAGE_MARGINAL_HOST"]()
