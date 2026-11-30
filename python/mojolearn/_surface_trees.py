"""THE TREES LANE'S HOST SURFACE FRAGMENT.

Owned by the `trees` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The names this lane may declare are its own:

  GPU_BINDINGS          ("_mojolearn_x_trees",) once bindings/build_x_trees.sh builds
                        it; every packaging list then carries it
                        (`host_surface.py --expansion-gpu-bindings`)
  FAMILIES              (dict(family="x_trees", binding="_mojolearn_x_trees_host",
                        routes="_mojolearn_x_trees", ...),), the same keys as a
                        family in host_surface.FAMILIES
  TRAINING_LANE_NAMES   {lane: "the name the docs use"} for the family's training_lanes
  PUBLIC_PENDING_LANES  {lane: "no reference"} until a release record admits it
"""
GPU_BINDINGS = ("_mojolearn_x_trees",)
FAMILIES = (
    dict(
        family="x_trees",
        binding="_mojolearn_x_trees_host",
        routes="_mojolearn_x_trees",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "trees-dt-clf",
            "trees-dt-reg",
            "trees-dt-random",
            "trees-rf-weighted",
            "trees-et-deviance",
            "trees-gbdt-multirmse",
            # lane mf-imp6: GradientBoosting feature_importances_ (gbdt/gbdt_importance.mojo on the host column)
            "trees-gbdt-importances",
            "trees-bagging-clf",
            "trees-bagging-reg",
            "trees-adaboost-clf",
            "trees-adaboost-reg",
            # trees-dart-reg, trees-dart-clf, trees-dart-options, m-dart-score: the `dart` family
            # (python/mojolearn/host_surface.py; lane binding-split-e-1, 2026-11-28)
            "trees-random-embedding",
            "trees-voting-clf",
            "trees-voting-reg",
            "trees-stacking-clf",
            "trees-stacking-reg",
            "trees-multioutput",
            "trees-onevsrest",
            "trees-calibrated",
            "trees-oob-cv-link",
            "trees-shap-tree",
            "trees-shap-kernel",
            "trees-shap-permutation",
            # lane gbdt-import-1 (2026-11-29): ImportedTreeModel; RECORD OWED
            "trees-import-model",
            # lane shap-interact-1 (2026-11-29): TreeExplainer.shap_interaction_values; RECORD OWED
            "trees-shap-interactions",
            # lane shap-gbdt-1 (2026-11-29): TreeExplainer over GradientBoosting; RECORD OWED
            "trees-shap-gbdt",
            # lane verify-coverage-20261024: MultiOutputRegressor over Ridge,
            # the fused multi-target ridge predict (the ridge multi table's RM_PREDICT)
            "multioutput-ridge",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "check-generic-trees",
                        "generic-attrs-trees",
                        "generic-digest-trees",
                        "generic-params-trees",
                        "generic-pickle-trees",
                        "m-dt-reg-methods",
                        "m-multioutput-clf-score",
                        "m-multioutput-ridge-score",
                        "m-stacking-reg-calls",
                        "m-voting-clf-calls",
                        "trees-adaboost-clf-methods",
                        "trees-adaboost-reg-score",
                        "trees-bagging-clf-score",
                        "trees-bagging-reg-score",
                        "trees-calibrated-score",
                        "trees-dt-clf-methods",
                        "trees-onevsrest-score",
                        "trees-random-embedding-fit-transform",
                        "trees-stacking-clf-fit-transform",
                        "trees-stacking-clf-score",
                        "trees-voting-reg-fit-transform",
                        "trees-voting-reg-methods",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "DecisionTreeClassifier",
            "DecisionTreeRegressor",
            "BaggingClassifier",
            "BaggingRegressor",
            "AdaBoostClassifier",
            "AdaBoostRegressor",
            "RandomTreesEmbedding",
            "VotingClassifier",
            "VotingRegressor",
            "StackingClassifier",
            "StackingRegressor",
            "MultiOutputClassifier",
            "MultiOutputRegressor",
            "OneVsRestClassifier",
            "CalibratedClassifierCV",
            "TreeExplainer",
            "KernelExplainer",
            "PermutationExplainer",
            "ImportedTreeModel",
        ),
        display="the trees expansion lane's ensemble glue",
        host_modules=("xtrees/ops.mojo", "providers/python/xtrees_api_pyapi_door.mojo", "xtrees/api_kernels.mojo", "xtrees/shap.mojo", "xtrees/agnostic.mojo", "xtrees/agnostic_host.mojo",
                      "xtrees/tree_import.mojo", "xtrees/tree_import_units.mojo", "xtrees/tree_import_host.mojo"),
        exports=(
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            "label_weights_native_api_v1",
            "x_trees_host_numeric_mode", "x_trees_host_vendor", "x_trees_host_column", "x_trees_host_sabotage",
            "x_trees_numeric_mode", "x_trees_vendor",
            "x_trees_sample_indices", "x_trees_weighted_sample", "x_trees_gather_f32", "x_trees_gather_i32",
            "x_trees_accumulate", "x_trees_accumulate_onehot", "x_trees_accumulate_cols", "x_trees_accumulate_cols_many",
            "x_trees_argmax_rows", "x_trees_argmax_rows_f32", "x_trees_scale", "x_trees_softmax_rows", "x_trees_scale_to_f32", "x_trees_put_f32",
            "x_trees_samme_step", "x_trees_r2_step", "x_trees_weighted_median",
            "x_trees_apply", "x_trees_tree_score_add", "x_trees_uniform",
            "x_trees_onehot_leaves", "x_trees_transpose_f32", "x_trees_log64",
            "x_trees_normalize_rows", "x_trees_scatter", "x_trees_platt_fit", "x_trees_platt_apply",
            "x_trees_isotonic_fit", "x_trees_isotonic_predict", "x_trees_tree_shap_prepare", "x_trees_tree_shap",
            "x_trees_leaf_newton_rows", "x_trees_accumulate_rows",
            "x_trees_check_weights_f32", "x_trees_mul_f32",
            "x_trees_exact_sum_f32", "x_trees_margin2",
            "x_trees_platt_apply_strided", "x_trees_isotonic_predict_strided", "x_trees_complement_pairs",
            "x_trees_indicator_codes", "x_trees_column_f64",
            "x_trees_transpose_f64", "x_trees_bag_rows", "x_trees_unseen_rows",
            "x_trees_stack_w64", "x_trees_rows_any_unset", "x_trees_binary_proba", "x_trees_exact_sum",
            "x_trees_count_rows", "x_trees_count_equal", "x_trees_oob_r2", "x_trees_class_counts",
            "x_trees_remap_cols", "x_trees_positive_codes", "x_trees_spread_leaves", "x_trees_leaf_numbering",
            "x_trees_iota_i32", "x_trees_fill_class_major_f64", "x_trees_code_counts", "x_trees_class_rows",
            # fam2-forests: native tree shape, SHAP device-model entries (the x_trees_dart_* round and
            # predict entries left with lane calltable-gbdt-forest-dart: native DART table only)
            "x_trees_tree_shape",
            # perf lanes: the fused OneVsRest and calibrated-probability epilogues
            "x_trees_ovr_assemble", "x_trees_calibrated_proba",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            "x_trees_tree_shap_cache_create", "x_trees_tree_shap_cache_values", "x_trees_tree_shap_cache_release",
            "x_trees_tree_shap_cache_enabled", "x_trees_forest_auxiliary", "x_trees_fast_switches",
            "x_trees_device_folds", "x_trees_class_priors", "x_trees_dart_thresholds",
            "x_trees_dart_rescale", "x_trees_normalized_weights",
            # resident permutation SHAP over the linear model (IDN_PSHAP_RESIDENT, the IDENTICAL default since 2026-10-11);
            # the explainers' stages are glue operations since lane bm-rest-shap (xtrees/glue_runs.mojo XT_KSHAP_*)
            "x_trees_pshap_linear_ok",
            # lane gbdt-import-1: imported XGBoost / LightGBM models
            "x_trees_import_load", "x_trees_import_objective", "x_trees_import_predict", "x_trees_import_release",
            # lane shap-interact-1: SHAP interaction values, TreeSHAP over imported models
            "x_trees_tree_shap_interactions", "x_trees_tree_shap_cache_interactions", "x_trees_import_shap_prepare",
            "x_trees_import_shap_values", "x_trees_import_shap_interactions", "x_trees_import_shap_release",
            # lane gbdt-gaps-1: the imported model's stored feature names
            "x_trees_import_feature_names",
            # lane shap-gbdt-1: the release of a GradientBoosting explainer and its converted forest
            "x_trees_import_shap_release_model",
            # lane api-gaps-tab: ImportedTreeModel.predict(pred_contribs / pred_interactions)
            "x_trees_import_shap_contribs",
        ),
        gate="tools/algos_lane_check.sh",
        wheel_note="Ships: the trees expansion lane's ensemble glue (pass 1, PENDING).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "trees-dt-clf": "DecisionTreeClassifier",
    "trees-dt-reg": "DecisionTreeRegressor",
    "trees-dt-random": "DecisionTreeClassifier splitter=random",
    "trees-rf-weighted": "RandomForestClassifier weighted objective",
    "trees-et-deviance": "ExtraTreesRegressor poisson, gamma, inverse_gaussian",
    "trees-gbdt-multirmse": "GradientBoosting MultiRMSE (multi-target regression)",
    "trees-gbdt-importances": "GradientBoosting feature_importances_",
    "trees-bagging-clf": "BaggingClassifier",
    "trees-bagging-reg": "BaggingRegressor",
    "trees-adaboost-clf": "AdaBoostClassifier",
    "trees-adaboost-reg": "AdaBoostRegressor",
    "trees-dart-reg": "DARTRegressor",
    "trees-dart-clf": "DARTClassifier",
    "trees-dart-options": "DARTClassifier multiclass and LightGBM options",
    "trees-random-embedding": "RandomTreesEmbedding",
    "trees-voting-clf": "VotingClassifier",
    "trees-voting-reg": "VotingRegressor",
    "trees-stacking-clf": "StackingClassifier",
    "trees-stacking-reg": "StackingRegressor",
    "trees-multioutput": "MultiOutputRegressor",
    "trees-onevsrest": "OneVsRestClassifier",
    "trees-calibrated": "CalibratedClassifierCV",
    "trees-oob-cv-link": "Bagging oob_score, native cv splitter objects and index pairs, KernelExplainer link=logit",
    "trees-shap-tree": "TreeExplainer",
    "trees-shap-kernel": "KernelExplainer",
    "trees-shap-permutation": "PermutationExplainer",
    "trees-import-model": "ImportedTreeModel",
    "trees-shap-interactions": "TreeExplainer.shap_interaction_values (own forests, DART, imported models)",
    "trees-shap-gbdt": "TreeExplainer over GradientBoosting (SHAP values and interactions)",
    "multioutput-ridge": "MultiOutputRegressor over Ridge",
    # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table (RECORD OWED)
    "check-generic-trees": "estimator.check across devices for every public tree and ensemble class",
    "generic-attrs-trees": "the fitted attributes and properties of every public tree and ensemble class",
    "generic-digest-trees": "digest_ and training_digest_ of every public tree and ensemble class",
    "generic-params-trees": "get_params, set_params and clone round trips of every public tree and ensemble class",
    "generic-pickle-trees": "pickle, deepcopy and clone-refit round trips of every public tree and ensemble class",
    "m-dart-score": "DARTRegressor, DARTClassifier: score",
    "m-dt-reg-methods": "DecisionTreeRegressor: public methods",
    "m-multioutput-clf-score": "MultiOutputClassifier, DecisionTreeClassifier: score",
    "m-multioutput-ridge-score": "MultiOutputRegressor, Ridge: score",
    "m-stacking-reg-calls": "StackingRegressor, DecisionTreeRegressor: call forms",
    "m-voting-clf-calls": "VotingClassifier, DecisionTreeClassifier, RandomForestClassifier: call forms",
    "trees-adaboost-clf-methods": "AdaBoostClassifier: public methods",
    "trees-adaboost-reg-score": "AdaBoostRegressor: score",
    "trees-bagging-clf-score": "BaggingClassifier: score",
    "trees-bagging-reg-score": "BaggingRegressor: score",
    "trees-calibrated-score": "CalibratedClassifierCV: score",
    "trees-dt-clf-methods": "DecisionTreeClassifier: public methods",
    "trees-onevsrest-score": "OneVsRestClassifier: score",
    "trees-random-embedding-fit-transform": "RandomTreesEmbedding: fit_transform",
    "trees-stacking-clf-fit-transform": "StackingClassifier, DecisionTreeClassifier, RandomForestClassifier: fit_transform",
    "trees-stacking-clf-score": "StackingClassifier: score",
    "trees-voting-reg-fit-transform": "VotingRegressor, DecisionTreeRegressor, RandomForestRegressor: fit_transform",
    "trees-voting-reg-methods": "VotingRegressor: public methods",
}
PUBLIC_PENDING_LANES = {
    "multioutput-ridge": "unwatched",
    # lane mf-imp6 (2026-11-23): no release record carries its hash yet; the release's one verification records it
    "trees-gbdt-importances": "no reference",
    # lanes gbdt-import-1, shap-interact-1, shap-gbdt-1 (2026-11-29): new lanes; RECORD OWED (the release's one
    # verification records them; smoke2-trees-neighbors found them in neither the table nor this list)
    "trees-import-model": "no reference",
    "trees-shap-gbdt": "no reference",
    "trees-shap-interactions": "no reference",
    }
