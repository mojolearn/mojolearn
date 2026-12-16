# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROB UNIT'S SEAM IDS (lane untangle-classical, 2026-12-09): the ids the prob family unit
(capi/split/unit_prob.mojo: NaiveBayes, Discriminant, Gp) answers under core/split_unit.mojo SPLIT_OP_SEAM, in this
lane's range 400-409. A leaf: no imports, so the single form (gaussian_process/seam_prob.mojo), its split form
(capi/split/front/gaussian_process/seam_prob.mojo, staged over it in a split build) and the unit root read the same
words.

THE RULE: another family's COARSE use of the prob family's code (a route row naming the GP table as a member's entry,
once per construction) goes through these seams; nothing here is called per row, per element or per iteration.
"""

# ---- gaussian_process/seam_prob.mojo: the GP device table, handed out once per Cholesky route (construction)
#: no ints after the seam id; the answer (result word) the code address of `gp_native_v1[GPDeviceKernels]`.
comptime SEAM_PROB_GP_DEVICE_TABLE = 400

# ---- naive_bayes/seam_nb_publish.mojo: the NaiveBayes / Discriminant member tables published under the x_prep
# transport's key, once per process (the transport's publication at its image initialization)
#: ints[1] mode, ints[2] vendor word, ints[3] the publisher address; the answer 0.
comptime SEAM_PROB_NB_PUBLISH = 401
comptime SEAM_PROB_DA_PUBLISH = 402
