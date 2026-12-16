# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# The sabotage switches of lane scvi-2's arms (2026-11-29; tools/identity_lanes/coverage_sabotage.tsv, the scvi-2
# group). Off in every build; each arm's patch switches one on. The plain name faults the device executor only,
# _HOST the host executor only. Lanes neural-scvi and ops-count-samplers (the old tools/identity_lanes/scvi.py, deleted; at 838ad63a2e) catch them:
#   KL: the SCVI graph's KL(q(z) || N(0, I)) drops its -n_latent / 2 constant (every loss, ELBO and trained weight
#       moves: autograd/scvi_model.mojo _ScviGraph.forward).
#   SAMPLE_COUNTER: poisson_sample ignores its counter (autograd/special_api.mojo spf_poisson_sample), so a counter
#       other than 0 draws the counter-0 counts.
from std.sys.compile import is_defined

comptime SCVI_SABOTAGE_KL = is_defined["MOJOLEARN_SCVI_SABOTAGE_KL"]()
comptime SCVI_SABOTAGE_KL_HOST = is_defined["MOJOLEARN_SCVI_SABOTAGE_KL_HOST"]()
comptime SCVI_SABOTAGE_SAMPLE_COUNTER = is_defined["MOJOLEARN_SCVI_SABOTAGE_SAMPLE_COUNTER"]()
comptime SCVI_SABOTAGE_SAMPLE_COUNTER_HOST = is_defined["MOJOLEARN_SCVI_SABOTAGE_SAMPLE_COUNTER_HOST"]()
# lane scvi-3 (2026-11-29), two more switches, the same rule (plain: device executor, _HOST: host executor):
#   CSR_ROWS: a CSR row block densified drops each row's last stored value (autograd/special_api.mojo
#       spf_csr_rows_into launches OP_SPF_CSR_ROWS_SAB), so a sparse fit and its outputs move.
#   LN_MEAN: the logistic-normal latent mean draws one noise vector for every draw (OP_SPF_LN_MEAN_SAB), so the
#       mean of mc_samples draws becomes one draw's softmax.
comptime SCVI_SABOTAGE_CSR_ROWS = is_defined["MOJOLEARN_SCVI_SABOTAGE_CSR_ROWS"]()
comptime SCVI_SABOTAGE_CSR_ROWS_HOST = is_defined["MOJOLEARN_SCVI_SABOTAGE_CSR_ROWS_HOST"]()
comptime SCVI_SABOTAGE_LN_MEAN = is_defined["MOJOLEARN_SCVI_SABOTAGE_LN_MEAN"]()
comptime SCVI_SABOTAGE_LN_MEAN_HOST = is_defined["MOJOLEARN_SCVI_SABOTAGE_LN_MEAN_HOST"]()
