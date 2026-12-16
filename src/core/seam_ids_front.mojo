# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE untangle-front (2026-12-09; range 430-449, core/split_unit.mojo SPLIT_OP_SEAM): the shared
core's calls into a family that this lane cut. The front's split forms (capi/split/front/core/seam_schema_finish.mojo,
seam_door_family.mojo, seam_capi_results.mojo) send them; the family's unit answers each with the direct call the
single form makes (the `front_seam_*_answer` function its unit root asks). Words only.

Every one is crossed once per user operation: a construction (the schema finishes), a fit (the outlier label, the
TargetEncoder splits), a construction / set_params (the TargetEncoder cv capture), a property read (Sequential.layers,
a conformal held model, CausalLM.blocks). None sits in a loop over rows, elements, steps or members."""

# ---- the schema table's estimator finishes (core/seam_schema_finish.mojo): addresses [the caller's List[Float64] words],
# ints [seam, kind]. Once per construction / set_params of such an estimator.
#: GaussianProcess kernels (gaussian_process/gp_schema.mojo `gp_kernel_schema_finish`; the GP family's unit)
comptime SEAM_FINISH_GP_KERNEL = 430
#: GaussianProcessRegressor / Classifier (gaussian_process/gp_schema.mojo `gp_schema_finish`)
comptime SEAM_FINISH_GP = 431
#: LinearSVC / LinearSVR (glm/linear_svm_schema.mojo `linear_svm_schema_finish`; the LINEAR_SVM family's unit)
comptime SEAM_FINISH_LINEAR_SVM = 432
#: LogisticRegression (glm/logistic_schema.mojo `logistic_schema_finish`; the LOGISTIC family's unit)
comptime SEAM_FINISH_LOGISTIC = 433
#: the SGD estimators (x_linear/sgd_schema.mojo `sgd_schema_finish`; the SGD family's unit)
comptime SEAM_FINISH_SGD = 434
#: the XLINEAR estimators (x_linear/xlinear_schema.mojo `xlinear_schema_finish`; the XLINEAR family's unit)
comptime SEAM_FINISH_XLINEAR = 435
#: DecisionTree (xtrees/tree_schema.mojo `tree_schema_finish`; the TREE family's unit)
comptime SEAM_FINISH_TREE = 436

# ---- the host door's family calls (core/seam_door_family.mojo)
#: RadiusNeighborsClassifier's outlier_label block (cluster/member_outlier_label.mojo `outlier_label_block`):
#: addresses [record, classes, the caller's List[Int32]], ints [seam, codes_count, outputs]. Once per such fit.
comptime SEAM_OUTLIER_LABEL_BLOCK = 440
#: TargetEncoder's cv splits of one fit_transform (x_prep/prep_target_splits.mojo `prep_target_splits`): addresses
#: [record, call, est, held, the caller's Bool], ints [seam]. Once per Prep fit_transform given such a cv.
comptime SEAM_PREP_TARGET_SPLITS = 441
#: TargetEncoder's cv spec copied at construction (`prep_target_cv_capture`): addresses [record], ints [seam]. Once
#: per construction / set_params of a Prep state.
comptime SEAM_PREP_TARGET_CV_CAPTURE = 442
#: Sequential.layers (autograd/sequential_layers_result.mojo `sequential_layers_result`): addresses [plan, the caller's
#: List[ResultArray]], ints [seam, state]. Once per read of the property.
comptime SEAM_SEQUENTIAL_LAYERS = 443

# ---- the C root's RESULT attributes (core/seam_capi_results.mojo)
#: a conformal class's estimator_ / estimators_ (conformal/conformal_held_result.mojo `conformal_held_result`):
#: addresses [plan, name, the caller's List[ResultArray]], ints [seam, state]. Once per read of the attribute.
comptime SEAM_CONFORMAL_HELD = 444
#: CausalLM.blocks (transformer/causal_blocks_result.mojo `causal_blocks_result`): addresses [the caller's
#: List[ResultArray]], ints [seam, entry address, handle]. Once per read of the attribute.
comptime SEAM_CAUSAL_BLOCKS = 445
