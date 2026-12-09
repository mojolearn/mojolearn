# SPDX-License-Identifier: Apache-2.0
"""THE SEAM IDS OF LANE untangle3 (2026-12-09), in its range 600-639: the ids a unit answers under
core/split_unit.mojo SPLIT_OP_SEAM for another family's coarse use of its code. A leaf: no imports, so each single form,
its split form (capi/split/front/<same path>, staged over it in a split build) and the unit root read the same words.

THE RULE: a coarse use (a whole fit's run, a whole build's loop) goes through these seams ONCE per public operation; the
loops (rounds, subspaces, rows) run inside the unit that answers. Nothing here is called per row, per round, per
subspace, per tree or per step.
"""

# ---- xtrees/seam_ada_fit.mojo: one AdaBoost fit's boosting rounds (xtrees/trees_ada_fit_run.mojo `ada_fit_run`, the
# forest member's run and the per-round loop), asked by the META member (ensemble/ensemble_member.mojo `_fit_ada`) once
# per AdaBoost fit; answered by the trees unit (capi/split/unit_trees.mojo).
#: addresses [the caller's AdaFitPlan, the caller's AdaFitResult (the unit assigns the run's result into it)]; no ints
#: after the id; no answer word.
comptime SEAM_META_ADA_FIT = 600

# ---- cluster/seam_pq_codebooks.mojo: the IVF-PQ device build's subspace codebooks (cluster/pq_codebooks_device.mojo
# `pq_codebooks_subspaces`: per subspace the gather kernel and the k-means fit), asked by the nbr stack's IVF-PQ build
# (x_ann/ivf_pq_device.mojo `_codebooks`) once per PQ build; answered by the cluster unit in a GPU build.
#: addresses [ctx (DeviceContext), dr (float32 DeviceBuffer), drows (int32 DeviceBuffer), rows (List[Int]), codebooks
#: (List[Float32]), cbs (AnnStages)]; ints after the id [use_rows (1/0), n_train, rot_dim, pq_dim, pq_len, n_codes,
#: pq_iters, seed, cb_len]; no answer word.
comptime SEAM_PQ_CODEBOOKS = 601
