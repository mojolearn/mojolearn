# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# The sabotage switches of lane scvi-2's arms (2026-11-29; tools/identity_lanes/coverage_sabotage.tsv, the scvi-2
# group). Off in every build; each arm's patch switches one on. The plain name faults the device executor only,
# _HOST the host executor only. Lanes neural-scvi and ops-count-samplers (tools/identity_lanes/scvi.py) catch them:
#   KL: the SCVI graph's KL(q(z) || N(0, I)) drops its -n_latent / 2 constant (every loss, ELBO and trained weight
#       moves: autograd/scvi_model.mojo _ScviGraph.forward).
#   SAMPLE_COUNTER: poisson_sample ignores its counter (autograd/special_api.mojo spf_poisson_sample), so a counter
#       other than 0 draws the counter-0 counts.
from std.sys.compile import is_defined

comptime SCVI_SABOTAGE_KL = is_defined["MOJOLEARN_SCVI_SABOTAGE_KL"]()
comptime SCVI_SABOTAGE_KL_HOST = is_defined["MOJOLEARN_SCVI_SABOTAGE_KL_HOST"]()
comptime SCVI_SABOTAGE_SAMPLE_COUNTER = is_defined["MOJOLEARN_SCVI_SABOTAGE_SAMPLE_COUNTER"]()
comptime SCVI_SABOTAGE_SAMPLE_COUNTER_HOST = is_defined["MOJOLEARN_SCVI_SABOTAGE_SAMPLE_COUNTER_HOST"]()
