# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# release-only fault driver (no native-check marker: a round never runs it; it compares lanes with their references)
"""The fault arms' driver of the core verify lanes (lane coverage, 2026-12-08): each test runs named core verify lanes
(core/core_verify.mojo `verify_outcomes`, the lane's one call on this library's column) and requires MATCHED, the
lane's digest equal to its recorded reference (core/verify_references.json). A fault arm of
tools/identity_lanes/native_faults.checks (block "coverage-c") changes one arithmetic or order step of a body a lane
runs; its lane then reads DIFFERS and the test fails, which is how the arm is proven caught by the verify lane itself.

RELEASE ONLY (AGENTS.md part 1, "RELEASE-ONLY WORK"): comparing lanes with their references happens once, at the
release, on the CPU column the references were recorded from. This file therefore carries no `# native-check:` marker
(tools/ops/native_testsuite.sh never builds it in a round); tools/ops/native_fault_runner.py builds and runs it
for its rows. Light: each lane is one call on its conformance fixture (a few values). Serial by nature: a handful of
one-call lanes, each a few microseconds; the lane order is the tests' order.
"""
from std.testing import TestSuite
from std.sys.compile import is_defined
from core.core_verify import verify_lane_find, verify_outcomes
from core.verify_types import VERIFY_OUTCOME_MATCHED
from checks.native_tests.testsuite_cases import require as _require
# lane w110-verify-c-interface: a verify lane runs through the C library's exported functions (core/verify_c.mojo), which
# the C root publishes; this program imports the core without loading the library, so it compiles the C root and
# publishes them itself before its first lane (the lanes then run exactly as mojolearn_verify_run runs them).
# WHY THE C ROOT IS COMPILED HERE, not loaded (lane w110f, asked by its brief): a fault arm is a SOURCE patch of a body
# a lane runs, and this program is what tools/ops/native_fault_runner.py rebuilds per arm; the entries it calls must
# therefore be compiled from the patched tree, in this image. Loading the built library instead would run the
# unpatched bodies (or need the whole library rebuilt per arm). The C root adds its own module to a closure that
# already held every family through the lane run's hubs; core/verify_run.mojo itself no longer imports those hubs.
# WHERE THIS PROGRAM LIVES (lane w406-merge-checks, 2026-12-16): it compiles the C root, so it is a program of the C
# library tree, beside capi/tests/capi_error_check.mojo; it was checks/native_tests/verify_lane_faults.mojo, the one
# file outside capi/ importing capi/ (tools/ops/check_python_only_in_adapter.py --adapter-imports: capi/ is imported by
# nothing outside it). Its fault rows (tools/identity_lanes/native_faults.checks) name it here.
from capi.mojolearn_core_capi import verify_publish_c_entries


def _matched(name: String) raises:
    """Lane `name` runs once (no tamper) and matches its recorded reference."""
    verify_publish_c_entries()  # one slot fetch and one acquire load after the first lane
    var outcomes = verify_outcomes(verify_lane_find(name), 0)
    _require(len(outcomes) >= 1, name + ": the lane gave no outcome")
    ref o = outcomes[0]
    _require(o.outcome == VERIFY_OUTCOME_MATCHED, name + ": outcome " + String(o.outcome) + " (0 MATCHED), digest "
             + o.digest + ", expected " + o.expected + " " + o.text)


def test_metrics_curves() raises:
    _matched(String("metrics.roc_curve"))
    _matched(String("metrics.det_curve"))
    # audit w550-a6a: the other two sites of THE pos_label rule (metrics/metrics_fn_labels.mojo fn_curve_pos), whose
    # lanes core/sabotage/c_curve_positive_zero.patch moves too (pos_label None, y_true {0, 1})
    _matched(String("metrics.precision_recall_curve"))
    _matched(String("metrics.ranking_report"))


def test_metrics_thresholds_calibration_consensus() raises:
    # lane w550-a6: metrics.confusion_matrix_at_thresholds and metric_at_thresholds on roc_curve's curve stage,
    # calibration.calibration_curve on the grouped reduction, metrics.consensus_score on the Jaccard units and the host
    # assignment (their arms: x_metrics/sabotage/c_cmt_tns_total.patch, c_mat_correct_fp.patch, calibration_bins.patch,
    # c_bic_union.patch, optimize/sabotage/assignment.patch; core/sabotage/c_curve_positive_zero.patch moves the first
    # and the third too); optimize.linear_sum_assignment, the assignment's own public name (audit w550-a6a), whose lane
    # optimize/sabotage/assignment.patch moves (its first case's second row takes a two-step path)
    _matched(String("metrics.confusion_matrix_at_thresholds"))
    _matched(String("metrics.metric_at_thresholds"))
    _matched(String("calibration.calibration_curve"))
    _matched(String("metrics.consensus_score"))
    _matched(String("optimize.linear_sum_assignment"))


def test_metrics_label_scores() raises:
    _matched(String("metrics.accuracy_score"))
    _matched(String("metrics.multilabel_confusion_matrix"))


def test_metrics_cluster_pairs() raises:
    _matched(String("metrics.rand_score"))
    _matched(String("metrics.adjusted_rand_score"))
    _matched(String("metrics.mutual_info_score"))
    _matched(String("metrics.homogeneity_score"))
    _matched(String("metrics.completeness_score"))
    _matched(String("metrics.v_measure_score"))
    _matched(String("metrics.fowlkes_mallows_score"))
    _matched(String("metrics.entropy"))


def test_metrics_cluster_geometry() raises:
    _matched(String("metrics.silhouette_samples"))
    _matched(String("metrics.silhouette_score"))
    _matched(String("metrics.calinski_harabasz_score"))
    _matched(String("metrics.davies_bouldin_score"))


def test_model_selection_scorer_names() raises:
    _matched(String("metrics.get_scorer_names"))


def test_devices_fits() raises:
    # round 3 (lane w520-d2, 2026-12-20: was test_parallel_classical_fits over the parallel_classical functions' lanes):
    # the estimators' own fits with `devices` set (core/schema/verify_lanes.d/multi_gpu_drivers.json), each lane
    # digesting the fitted state. The multi-device drivers run on a GPU library only (on the CPU column `devices` does
    # not apply and the ordinary fit runs), so the arms of the drivers' code say `# column: gpu`; the two forecasters'
    # lanes run on the CPU column too (their ordinary fits there: coverage-c-hw-fit-last-point's lane)
    # (lane w520-d2a: the fit-only lanes of SVC, GaussianProcessRegressor, GaussianMixture, Cholesky, ARIMA and
    # ExponentialSmoothing are riders of the lane that makes the same fit; selected by name, a rider runs whole, as the
    # lane it is. The weighted binary LogisticRegression and the nested Pipeline lane joined)
    comptime if is_defined["MOJOLEARN_COLUMN_CPU"]():
        _matched(String("distributed.driver_arima_fit"))
        _matched(String("distributed.driver_exponential_smoothing_fit"))
    else:
        var names: List[String] = [
            "distributed.driver_logistic", "distributed.driver_logistic_binary", "distributed.driver_gram_ridge",
            "distributed.driver_gram_tsvd", "distributed.driver_tsqr_ols", "distributed.driver_kmeans",
            "distributed.driver_coordinate_descent", "distributed.driver_svm", "distributed.driver_gaussian_process",
            "distributed.driver_dbscan", "distributed.driver_gaussian_mixture", "distributed.driver_hdbscan",
            # audit w1012a: the distance table's rows split over the devices
            "distributed.driver_hdbscan_metric",
            "distributed.driver_cholesky", "distributed.driver_kernel_ridge", "distributed.driver_arima_fit",
            "distributed.driver_exponential_smoothing_fit", "distributed.driver_nested_pipeline",
            # lane w853: the seeds dealt to the folds are the same on two ranks as on one device
            "distributed.driver_cross_val_score_stream",
            # lane w1001: a y of several columns, each fold through its device's own fold scoring
            "distributed.driver_cross_val_score_outputs",
            # lane w540-p4 (NO_DUPLICATES P4): the four PARALLEL holders' lanes, now the estimators' own devices (the
            # drivers that keep per-device state between calls, parallel/parallel_devices_kept.mojo); their arms (the
            # radius join: coverage-c-parallel-radius-self-short) say `# column: gpu`
            "identity.neighbors-devices.kneighbors", "identity.neighbors-devices.radius",
            "identity.neighbors-devices.reference-predict", "identity.psd-reference-proba", "identity.psd-queries-kde",
            "identity.forest-devices.predict", "identity.ivf-devices.search", "identity.ivf-distributed"]
        for i in range(len(names)):  # small-loop(the lanes, one run each)
            _matched(names[i])


def test_require_identical() raises:
    _matched(String("linalg.require_identical"))


def test_rank_genes_groups_logreg() raises:
    _matched(String("rank_genes_groups"))


def test_search_scoring_lanes() raises:
    # lane parity-large-c (round 2, W7 registered by lane parity-wiring): a search's score with `scoring` and its
    # nested meta base (core/sabotage/search_score_sign.patch, search_nested_key_dropped.patch)
    _matched(String("GridSearchCV.score_scoring"))
    _matched(String("GridSearchCV.meta_base_nested"))


def test_iterable_cv_lane() raises:
    # lane parity-large-c (G18): the explicit folds' splitter `_IterableCV` (its schema lane: split over the
    # conformance fold words; core/sabotage/split_listed_sides.patch swaps train and test)
    _matched(String("_IterableCV"))


def test_verify_graph_lanes() raises:
    # the 19 lanes of parity-large-c (G16); the five with kept picks (`also`) read their restored / checkpointed
    # states through core/core_verify.mojo `_keep_picks`
    var names: List[String] = [
        "graph.attention_shared_projection", "graph.attention_shared_projection_eager", "graph.gradient_diagnostics",
        "graph.gradient_accumulate", "graph.view_permute_optimized", "graph.view_reshape_optimized",
        "graph.view_copy_barrier", "graph.view_detach_barrier", "graph.conditional_training_lazy_otherwise",
        "graph.conditional_training_constant_branch", "graph.conditional_resume_uninterrupted",
        "graph.conditional_resume_restored", "graph.tied_normalization_vjp", "graph.tied_normalization_vjp_otherwise",
        "graph.tied_normalization_run", "graph.tied_normalization_restored", "graph.control_checkpoint_if",
        "graph.control_checkpoint_while", "graph.control_checkpoint_empty"]
    for i in range(len(names)):  # small-loop(the nineteen lanes, one run each)
        _matched(names[i])


def test_seed_unseeded_model_fit() raises:
    # round 4 (the seeds decision): an unseeded MLPClassifier fit is the fixed group's: its reference, and the same
    # digest twice (seed.mlp_unseeded_again's same_as, judged inside the second lane's run)
    _matched(String("seed.mlp_unseeded"))
    _matched(String("seed.mlp_unseeded_again"))


def test_default_twice() raises:
    # lane w710: THE DEFAULT TWICE (core/schema/verify_lanes.d/default_twice.json), one unseeded call and the same call
    # again for each place a None seed gets its number: core/sabotage/w710_seed_none_sampler_entropy.patch (the first
    # three), w710_seed_none_search_entropy.patch, w710_random_state_none_entropy.patch (k-means),
    # w710_gbdt_seed_none_entropy.patch and survx/sabotage/w710_rsf_seed_none_entropy.patch each move theirs
    var names: List[String] = ["default.random-stream", "default.fn.bootstrap", "default.sample.gaussian-mixture",
        "default.search.randomized", "default.fit.kmeans", "default.fit.gradient-boosting",
        "default.fit.survival-forest",
        # lane w714, whole programs of unseeded layers and Session draws: core/sabotage/c_seed_none_model_entropy.patch
        # moves the layers', autograd/sabotage/w714_session_draws_stand_still.patch the Session's
        "default.layers.cnn", "default.layers.graph", "default.layers.embedding", "default.session.dropout",
        "default.session.draws", "default.session.scan"]
    for i in range(len(names)):  # small-loop(the lanes, one run each and one again)
        _matched(names[i])
        _matched(names[i] + ".again")


def test_runtime_fixes() raises:
    # round 4: today's runtime fixes that changed a result, each caught by its own lane (lane coverage round 4)
    var names: List[String] = [
        "IPWEstimator", "DRLearner", "SLearner", "TLearner", "XLearner", "NearestNeighborMatch",
        "UNet", "SGD", "Adam", "AdamW", "RMSprop", "Adagrad", "Lion",
        "Adafactor", "LAMB", "Adamax", "NAdam", "Mamba1Block", "Mamba2Block", "Mamba3Block", "TransformerBlock",
        "LanguageModelTrainer", "identity.byte-lm-infer.sha256", "Embedding.forward",  # (was the lane
        # LanguageModelInference: its class was deleted 2026-12-17; the for_inference lane holds shape the same way)
        # parity-large-a's restored behaviours with a lane (G02, G05)
        "chem.morgan_fingerprint",  # (lane w540-p4: the retired parallel query holder.radius_self is identity.neighbors-devices.radius,
        # run with the devices lanes above: its arm is a GPU library's)
        # G07 (lane verify-forms): the fingerprint fit's rows, a make fitted on its own uint8 fit_arrays
        "NearestNeighbors.tanimoto"]
    for i in range(len(names)):  # small-loop(the lanes, one run each)
        _matched(names[i])


def test_devices_row_blocks() raises:
    # lane w520-d2 (was parallel_preprocessing.transform_scaler in test_runtime_fixes): the row-block methods of an
    # estimator with `devices` (parallel/parallel_devices_shard.mojo `devices_rows_call`), a GPU library only
    comptime if not is_defined["MOJOLEARN_COLUMN_CPU"]():
        _matched(String("distributed.driver_scaler_transform"))
        _matched(String("distributed.driver_rbf_sampler"))


def test_fit_output_lanes() raises:
    # lane verify-forms (2026-12-08): the fit on a lane's own arrays through fit_transform (core/core_verify.mojo
    # `_own_fit_digest`): label transformers on raw labels and an indicator, TargetEncoder with a splitter as cv
    var names: List[String] = [
        "MultiLabelBinarizer.classes_fit_transform", "LabelBinarizer.indicator_fit_transform",
        "LabelBinarizer.labels_fit_transform", "TargetEncoder.cv_splitter"]
    for i in range(len(names)):  # small-loop(the four lanes, one run each)
        _matched(names[i])


def test_dropout_tensor_lane() raises:
    # lane leftovers-b (parity-main G15 W4 b): Generator.dropout of a session tensor (the device dropout's own path,
    # training/generator_member.mojo `_tensor_draw`; arm training/sabotage/c_dropout_tensor_offset.patch)
    _matched("Generator.dropout_tensor")


def test_sequential_parameters_live() raises:
    # lane w600a (S1, S2; core/schema/verify_lanes.d/nn_module_params.json): optimizers constructed over a
    # Sequential's own parameters, stepped in place, and compile's per-class weights; arms of native_faults.checks
    # block coverage-c-w600 (w600_live_step_skipped, w600_state_rebuilt_per_step, w600_scaler_no_unscale,
    # w600_class_weight_denominator)
    _matched("identity.sequential-parameters-live.sgd")
    _matched("identity.sequential-parameters-live.lion")
    _matched("identity.sequential-parameters-live.adam")
    _matched("identity.sequential-parameters-live.adam-two-steps")
    _matched("identity.sequential-parameters-live.sgd-momentum")
    _matched("identity.sequential-parameters-live.two-optimizers")
    _matched("identity.sequential-parameters-live.grad-scaler")
    _matched("identity.sequential-parameters-live.resident")
    _matched("identity.sequential-parameters-live.two-models")
    # lane w605: the step where the parameters live (block coverage-c-w605: w605_kept_gradient_ignored,
    # w605_state_get_skipped, w605_pack_back_skipped; the w600 arms moved onto the new body)
    _matched("identity.sequential-parameters-live.sgd.device")
    _matched("identity.sequential-parameters-live.adam-two-steps.device")
    _matched("identity.sequential-parameters-live.two-optimizers.device")
    _matched("identity.sequential-parameters-live.adam-state")
    _matched("identity.sequential-parameters-live.adam-state.device")
    _matched("identity.sequential-parameters-live.lamb")
    _matched("identity.sequential-compile-class-weight.ignore")


def test_sequential_parameters_live_families() raises:
    # lane w703 (core/schema/verify_lanes.d/nn_module_params.json): every optimizer family and parameter groups over a
    # model's own parameters; arms of native_faults.checks block coverage-c-w703 (w703_bound_sgd_buffer_restarts,
    # _adam_step_stuck, _seq_group_rate, _maximize_dropped, _lamb_bias_dropped, _adafactor_step_stuck,
    # _radam_step_stuck), one a family
    _matched("identity.sequential-parameters-live.sgd-two-parameters")
    _matched("identity.sequential-parameters-live.adam-two-parameters")
    _matched("identity.sequential-parameters-live.groups-maximize.device")
    _matched("identity.sequential-parameters-live.rmsprop-groups")
    _matched("identity.sequential-parameters-live.lamb-groups")
    _matched("identity.sequential-parameters-live.adafactor-two-steps")
    _matched("identity.sequential-parameters-live.radam-two-steps")
    _matched("identity.sequential-parameters-live.radam-state")
    _matched("identity.sequential-parameters-live.adadelta-two-steps")
    _matched("identity.sequential-parameters-live.adadelta-maximize")
    # lane w703a (block coverage-c-w703a): the clip over every group, the state in PyTorch's layout, a caller's device
    # gradient
    _matched("identity.sequential-parameters-live.max-norm-groups")
    _matched("identity.sequential-parameters-live.square-state")
    _matched("identity.sequential-parameters-live.square-state-load")
    _matched("identity.sequential-parameters-live.square-state-adafactor")
    _matched("identity.sequential-parameters-live.sgd.lent")
    _matched("identity.sequential-parameters-live.grad-scaler.lent")


def test_sequential_configure_objects() raises:
    # lane w650 (S6; core/schema/verify_lanes.d/nn_sequential_configure_objects.json): Sequential.configure's loss,
    # optimizer and schedule objects; arm of native_faults.checks block coverage-c-w650 (w650_loss_reduction_dropped)
    _matched("identity.sequential-configure-objects.mse-sum")
    _matched("identity.sequential-configure-objects.huber-delta")
    _matched("identity.sequential-configure-objects.smooth-l1-beta")
    _matched("identity.sequential-configure-objects.l1-sum")
    _matched("identity.sequential-configure-objects.mse-size-average-false")  # audit w673
    _matched("identity.sequential-configure-objects.sgd-step")
    # lanes w701 / w701a (arm w701_optim2_rate_doubled)
    _matched("identity.sequential-configure-objects.radam-step")
    _matched("identity.sequential-configure-objects.radam-rectified")
    _matched("identity.sequential-configure-objects.adadelta-step")


def test_optim_task_o() raises:
    # lane w655 (task O; core/schema/verify_lanes.d/nn_optim_task_o.json): the sequence optimizers' maximize, Adam's
    # decoupled_weight_decay and OneCycleLR's three phases, each answer worked by hand; arms of native_faults.checks
    # block coverage-c-w655 (w655_maximize_not_negated, w655_adam_decoupled_dropped,
    # w655_one_cycle_three_phase_dropped)
    _matched("identity.optim-maximize.rmsprop-centered")
    # lane w703a: RAdam and Adadelta over arrays (arm w701_optim2_rate_doubled), LAMB's one clip over its groups (arm
    # w703a_lamb_clip_per_group)
    _matched("identity.optim-arrays.radam-two-steps")
    _matched("identity.optim-arrays.adadelta-maximize")
    _matched("identity.optim-arrays.lamb-groups")
    # lane w703b: the GradScaler over arrays, host and the caller's device tensors (arms w703b_array_unscale_skipped,
    # w703b_found_not_recorded)
    _matched("identity.grad-scaler-arrays.growth")
    _matched("identity.grad-scaler-arrays.growth.lent")
    _matched("identity.grad-scaler-arrays.skip")
    _matched("identity.grad-scaler-arrays.skip.lent")
    # lane w703c: Adafactor's factors, microbatch and replica gradients, the optimizer's own copies and a parameter that
    # becomes NaN, over host arrays and over the caller's device tensors (arms w703c_factor_state_lost,
    # w703c_first_list_combined, w703c_device_copies_dropped, w703d_param_nan_word)
    _matched("identity.optim-arrays.adafactor-factored")
    _matched("identity.optim-arrays.adafactor-factored.lent")
    _matched("identity.optim-arrays.accumulated")
    _matched("identity.optim-arrays.accumulated.lent")
    _matched("identity.optim-arrays.all-reduce")
    _matched("identity.optim-arrays.all-reduce.lent")
    _matched("identity.optim-arrays.resident")
    _matched("identity.optim-arrays.resident.lent")
    _matched("identity.optim-arrays.nan-parameter")
    _matched("identity.optim-arrays.nan-parameter.lent")
    _matched("identity.optim-arrays.nan-parameter-overflow")
    _matched("identity.optim-arrays.nan-parameter-overflow.lent")
    _matched("identity.optim-decoupled.adam")
    _matched("identity.native-schedule-series.onecycle_three_phase_hand")


def test_schedule_objects() raises:
    # lane w662 (task O; core/schema/verify_lanes.d/nn_schedule_objects.json): the schedules in PyTorch's form stepped
    # over their optimizer; arms of native_faults.checks block coverage-c-w662 (w662_schedule_write_skipped,
    # w662_base_from_group_zero)
    _matched("identity.schedule-object.sequential")
    _matched("identity.schedule-object.one-cycle-momentum")
    _matched("identity.schedule-object.two-groups")
    _matched("identity.schedule-object.plateau")
    # lane w701 (arm w701_schedule_epoch_skipped: the first six move; the two refusals keep their cells)
    _matched("identity.schedule-object.multi-step")
    _matched("identity.schedule-object.warm-restarts")
    _matched("identity.schedule-object.linear")
    _matched("identity.schedule-object.polynomial")
    _matched("identity.schedule-object.cyclic-triangular2")
    _matched("identity.schedule-object.chained")
    _matched("identity.schedule-object.lambda-refused")
    _matched("identity.schedule-object.multiplicative-refused")


def test_param_groups() raises:
    # lane w667 (task O; core/schema/verify_lanes.d/nn_param_groups.json): parameter groups for every optimizer (the
    # construction's groups, a sequence optimizer's group slots, add_param_group); arms of native_faults.checks block
    # coverage-c-w667 (w667_groups_share_lr, w667_added_group_dropped)
    _matched("identity.param-groups.sgd-construct-groups")
    _matched("identity.param-groups.adamw-no-decay")
    _matched("identity.param-groups.rmsprop-groups")
    _matched("identity.param-groups.add-param-group")


def test_sequential_torch_order() raises:
    # lane w640 (S3; core/schema/verify_lanes.d/nn_sequential_conv_order.json): Sequential.conv1d / conv2d in
    # PyTorch's order with dilation, groups beside it and padding='same'; arms of native_faults.checks block
    # coverage-c-w640 (w640_conv_old_order, w640_conv_dilation_ignored)
    _matched("identity.sequential-torch-order.conv1d-dilation")
    _matched("identity.sequential-torch-order.conv2d-dilation")
    _matched("identity.sequential-torch-order.conv1d-groups-dilation")
    _matched("identity.sequential-torch-order.conv1d-same")
    # lane w640 (S4; core/schema/verify_lanes.d/nn_sequential_forms.json): the declared, appended and built forms of one
    # model, and the declared input size; arms w640_decl_word_dropped, w640_declared_unchecked
    _matched("identity.sequential-forms.builder")
    _matched("identity.sequential-forms.declarations")
    _matched("identity.sequential-forms.append")
    _matched("identity.sequential-forms.conv-builder")
    _matched("identity.sequential-forms.conv-declarations")
    _matched("identity.sequential-forms.linear-in-features")
    _matched("identity.sequential-forms.linear-in-features-refused")
    # lane w640b (S4 item 3): the standalone layers read as declarations; arm w640b_standalone_padding_dropped
    _matched("identity.sequential-forms.standalone-builder")
    _matched("identity.sequential-forms.standalone")
    _matched("identity.sequential-forms.standalone-embedding")
    _matched("identity.sequential-forms.standalone-embedding-builder")
    _matched("identity.sequential-forms.standalone-refused")
    _matched("identity.sequential-forms.branch-in-features-refused")  # arm w640b_branch_declared_dropped
    # lane w640b (S4 item 1; core/schema/verify_lanes.d/nn_sequential_batch_first.json): batch_first both served, the
    # length-first input read transposed by its cast; arm w640b_batch_first_ignored
    _matched("identity.sequential-batch-first.batch")
    _matched("identity.sequential-batch-first.time")
    _matched("identity.sequential-batch-first.attention-time")
    _matched("identity.sequential-batch-first.attention-batch")
    _matched("identity.sequential-batch-first.mixed-refused")
    _matched("identity.sequential-batch-first.declared")
    # lane w640 (S5; core/schema/verify_lanes.d/nn_sequential_init.json): the seeded initial parameters, PyTorch's
    # distributions; arms w640_init_glorot_linear, w640_init_glorot_embedding
    _matched("identity.sequential-init.linear-conv")
    _matched("identity.sequential-init.embedding-attention")
    # lane w640 (S6; core/schema/verify_lanes.d/nn_sequential_modes.json): train() / eval(); arm w640_eval_ignored
    _matched("identity.sequential-modes.eval-forward")
    _matched("identity.sequential-modes.train-false-forward")
    _matched("identity.sequential-modes.eval-forward-float64")  # lane w716a


def test_sequential_refusals_and_wide_proba() raises:
    # lane w703e (core/schema/verify_lanes.d/nn_sequential_refusals.json): a refused fit leaves the model as it was;
    # predict_proba of a float64 / float16 model fitted with nll or bce_with_logits; arms of native_faults.checks block
    # coverage-c-w703e
    _matched("identity.sequential-refusals.warm-fit")
    _matched("identity.sequential-refusals.resumed-fit")
    _matched("identity.sequential-refusals.other-input-size")
    _matched("identity.sequential-refusals.layer-added")
    _matched("identity.sequential-refusals.no-parameters")  # lane w716a
    _matched("identity.sequential-refusals.no-layers")  # lane w721
    _matched("identity.sequential-wide-proba.bce-float64")
    _matched("identity.sequential-wide-proba.bce-float16")
    _matched("identity.sequential-wide-proba.nll-float64")


def test_nn_init_functions() raises:
    # lane w682 (task I; core/schema/verify_lanes.d/nn_init.json): mojolearn.nn.init's draws from their own Generators;
    # arms of native_faults.checks block coverage-c-w682 (w682_init_fan_out_for_fan_in: both kaiming lanes move;
    # w682_init_kaiming_slope_sqrt5 and w682_init_gain_dropped: the kaiming lanes move; the others keep their cells)
    _matched("identity.nn-init.kaiming-uniform")
    _matched("identity.nn-init.kaiming-normal.fan-out-relu")
    _matched("identity.nn-init.xavier-uniform")
    _matched("identity.nn-init.uniform.unit-stream")
    # lane w682b (arm w682b_init_kaiming_default_as_none: the default-a lane moves, .a-none keeps its cell)
    _matched("identity.nn-init.kaiming-uniform.default-a")
    _matched("identity.nn-init.kaiming-uniform.a-none")
    # lane w710a, draws with no generator (arm w710a_default_stream_stands_still: the first moves, the twin stays)
    _matched("identity.nn-init.default-generator.moves-on")
    _matched("identity.nn-init.default-generator.one-generator")
    # lane w714, layers made without a seed and a Session's unseeded draws (arms w710a_default_stream_stands_still: the
    # default.layers.* lanes WRONG, the two equal-shaped layers answer alike; w714_session_draws_stand_still: the
    # default.session.* lanes WRONG; the .stated twins, whose seeds are given, keep their cells under both)
    # (the unseeded lanes themselves, and each again: test_default_twice)
    _matched("default.layers.cnn.stated")
    _matched("default.layers.graph.stated")
    _matched("default.session.dropout.stated")
    _matched("default.session.draws.stated")
    _matched("default.session.scan.stated")
    # lane w714a (arms w714a_load_state_forgets_draws and w714_session_draws_stand_still: WRONG)
    _matched("default.session.resume")
    # lane w682c / audit w682d, THE WRITE-BACK (arm w682c_write_back_last_slice_dropped: the four written-back lanes
    # move; the C-order twin and the two refusal lanes keep their cells)
    _matched("identity.nn-init.constant.column-major-rank3")
    _matched("identity.nn-init.constant.strided-view")
    _matched("identity.nn-init.dirac.column-major-rank3")
    _matched("identity.clip-grad-norm.column-major-rank3")
    _matched("identity.clip-grad-norm.c-order-twin")
    # lane w701, the in-place arrays in the direct DLPack form (arm w701_dlpack_read_only_written: the refusal lane is
    # served; arm dlpack_byte_offset_dropped: the in-place lane's last two elements keep 9)
    _matched("identity.nn-init.constant.dlpack-in-place")
    _matched("identity.nn-init.constant.dlpack-read-only-refused")
    # lane w701, every nn.init function against a stated answer: arms w701_init_stream_late (every draw),
    # w701_init_pattern_last_element (the fills), w701_init_formulas (the gain's param, trunc_normal_'s bound, xavier's
    # fan_out, orthogonal_'s sign, sparse_'s ceiling)
    _matched("identity.nn-init.calculate-gain.leaky-relu-slope")
    _matched("identity.nn-init.uniform.float64")
    _matched("identity.nn-init.normal")
    _matched("identity.nn-init.trunc-normal")
    _matched("identity.nn-init.xavier-normal")
    _matched("identity.nn-init.orthogonal.tall")
    _matched("identity.nn-init.orthogonal.wide")
    _matched("identity.nn-init.sparse.row")
    _matched("identity.nn-init.sparse.values")
    _matched("identity.nn-init.sparse")  # lane w701b, arm w701b_init_sparse_extra_zero
    # lane w701b, a caller's `out` written in place: arm w701b_out_left_unwritten
    _matched("identity.special.expit.out")
    _matched("identity.special.gammaincc.out-float32")
    _matched("identity.fft.fft.out-pairs")
    _matched("identity.spatial.distance.cdist.out")
    _matched("identity.nn-init.constant")
    _matched("identity.nn-init.ones")
    _matched("identity.nn-init.zeros")
    _matched("identity.nn-init.eye")
    _matched("identity.nn-init.dirac")


def test_signal_integrate_functions() raises:
    # lane w530-t15: signal.detrend / convolve / correlate / zpk2tf / zpk2sos / sos2tf and integrate.trapezoid /
    # cumulative_trapezoid / simpson on their one bodies (their arms: signal/sabotage/c_detrend_*.patch,
    # c_conv_*.patch, c_fftconv_*.patch, c_zpk2tf_*.patch, c_zpk2sos_*.patch, c_sos2tf_*.patch, c_integ_*.patch,
    # core/sabotage/c_trapezoid_term_half.patch)
    _matched(String("signal.detrend"))
    _matched(String("signal.convolve"))
    _matched(String("signal.correlate"))
    _matched(String("signal.zpk2tf"))
    _matched(String("signal.zpk2sos"))
    _matched(String("signal.sos2tf"))
    _matched(String("integrate.trapezoid"))
    _matched(String("integrate.cumulative_trapezoid"))
    _matched(String("integrate.simpson"))


def test_cluster_hierarchy_functions() raises:
    # lane w530-t9: SciPy's cluster.hierarchy on the agglomerative body and the merge tree's bodies (their arms:
    # hierarchy/sabotage/c_linkage_*.patch, x_cluster/sabotage/c_agglo_condensed_*.patch, c_fcluster_*, c_cophenet_*,
    # c_leaves_list_*, c_inconsistent_*)
    _matched(String("cluster.hierarchy.linkage"))
    _matched(String("cluster.hierarchy.fcluster"))
    _matched(String("cluster.hierarchy.cophenet"))
    _matched(String("cluster.hierarchy.leaves_list"))
    _matched(String("cluster.hierarchy.inconsistent"))


def test_session_torch_conventions() raises:
    # lane w601 (PyTorch alignment Task N, N1-N3): the Session's torch conventions, each lane's answer worked by hand
    # in torch's (core/schema/verify_lanes.d/nn_session_torch.json); their arms: autograd/sabotage/
    # c_session_linear_layout_in_out.patch (linear's (in, out) reading: the non-square lanes refused, the square one
    # WRONG), c_session_mha_out_proj_in_out.patch (out_proj.weight read transposed: WRONG),
    # c_session_ce_class_weight_per_position.patch (the class weight read per position: refused),
    # c_session_ce_ignore_index_none.patch (the -100 refused at the read), c_session_backward_replaces.patch
    # (backward-accumulates WRONG) and c_session_zero_grad_keeps.patch (backward-zero-grad WRONG)
    var names: List[String] = [
        "identity.session-torch.linear-nonsquare", "identity.session-torch.linear-square",
        "identity.session-torch.linear-weight-grad", "identity.session-torch.mha-torch-weights",
        "identity.session-torch.ce-class-weight-ignore", "identity.session-torch.ce-class-weight-none",
        "identity.session-torch.backward-accumulates", "identity.session-torch.backward-zero-grad",
        # lane w601a: the fused class loss (Tape.cross_entropy_classes) of Session.cross_entropy and the top-level
        # cross_entropy; arms autograd/sabotage/c_session_ce_mean_counts_ignored.patch (ce-ignore-mean and
        # weighted-ignore WRONG) and c_session_ce_grad_unweighted.patch (ce-weight-grad and weighted-ignore WRONG)
        "identity.session-torch.ce-ignore-mean", "identity.session-torch.ce-all-ignored",
        "identity.session-torch.ce-weight-grad", "identity.cross-entropy-arms.weighted-ignore",
        "identity.cross-entropy-arms.all-ignored"]
    for i in range(len(names)):  # small-loop(the lanes, one run each)
        _matched(names[i])


def test_session_torch_signatures() raises:
    # lane w642 (PyTorch alignment Task N, N4-N6): the Session's torch signatures and shapes, each lane's answer worked
    # by hand in torch's conventions (core/schema/verify_lanes.d/nn_session_torch.json; G8 tape_layout.take,
    # G6b ops-attention-qkv.causal); their arms under autograd/sabotage/: c_session_embedding_old_order (padding-grad
    # refused), c_session_layer_norm_bias_ones, c_session_rms_norm_eps_old, c_session_huber_old_order (refused),
    # c_session_attention_causal_old_slot, c_session_rank1_column, c_session_arange_column, c_session_argmax_dim_none_axis,
    # c_session_flatten_start_one (refused), c_session_pad_first_axis_order, c_session_equal_always_true,
    # c_session_take_not_flat (refused); lane w642b (N5 defect 9, the recurrent initial and final states):
    # c_session_rnn_h0_no_recurrent, c_session_rnn_h0_reverse_first_time, c_session_lstm_cn_no_seed
    var names: List[String] = [
        "identity.session-torch.embedding-input-weight", "identity.session-torch.embedding-padding-grad",
        "identity.session-torch.layer-norm-no-affine", "identity.session-torch.rms-norm-default-eps",
        "identity.session-torch.huber-loss-order", "identity.ops-attention-qkv.causal",
        "identity.session-torch.tensor-1d-bias-row", "identity.session-torch.arange-row",
        "identity.session-torch.argmax-flat", "identity.session-torch.flatten-default",
        "identity.session-torch.pad-last-axis-pairs", "identity.session-torch.equal-truth",
        "identity.light.tape_layout.take", "identity.session-torch.rnn-h0-grad",
        "identity.session-torch.rnn-h0-grad-reverse", "identity.session-torch.gru-h0-grad-direct",
        "identity.session-torch.lstm-c0-cn-grad", "identity.session-torch.embedding-shape",
        # lane w647 (N6 item d, torch's keepdim=False default): arm c_session_keepdim_none_keeps (sum-dim-drops and
        # var-dim-drops WRONG; mean-keepdim-column is the keepdim=True form, unmoved, and pins that True still keeps)
        "identity.session-torch.sum-dim-drops", "identity.session-torch.mean-keepdim-column",
        "identity.session-torch.var-dim-drops",
        # lane w647 (Session leftover a, row 14): arms c_session_pow_number_refused (pow-number-exponent and
        # tape_elementwise.pow_scalar refused) and c_session_clamp_min_above_max_refused (clamp-min-above-max
        # refused); clamp-number-and-tensor pins the mixed form
        "identity.session-torch.pow-number-exponent", "identity.light.tape_elementwise.pow_scalar",
        "identity.session-torch.clamp-min-above-max", "identity.session-torch.clamp-number-and-tensor",
        "identity.light.tape_elementwise.clip",
        # lane w647 (Session leftover b): arm c_session_randperm_float_column (both refused)
        "identity.session-torch.randperm-indexes", "identity.light.tape_layout.gather_rows",
        # lane w647 (row 14, torch's keywords and torch-valid calls served): arms c_session_add_alpha_ignored
        # (add-alpha WRONG) and c_session_squeeze_non_unit_refused (squeeze-non-unit-dim refused); the others pin
        # their forms
        "identity.session-torch.add-alpha", "identity.session-torch.div-rounding-modes",
        "identity.session-torch.round-decimals", "identity.session-torch.softplus-beta-threshold",
        "identity.session-torch.squeeze-non-unit-dim", "identity.session-torch.expand-keep-dim",
        "identity.session-torch.matmul-vector"]
    for i in range(len(names)):  # small-loop(the lanes, one run each)
        _matched(names[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()


def test_cluster_decomposition_step_functions() raises:
    # lane w520-s3a: the function forms of the clustering / decomposition / covariance fits' steps (their arms:
    # x_cluster/sabotage/c_*.patch, x_decomp/sabotage/c_fastica_*.patch, c_fast_mcd_*.patch)
    _matched(String("cluster.kmeans_plusplus"))
    _matched(String("cluster.estimate_bandwidth"))
    _matched(String("cluster.get_bin_seeds"))
    _matched(String("cluster.cluster_optics_dbscan"))
    _matched(String("cluster.cluster_optics_xi"))
    _matched(String("decomposition.fastica"))
    _matched(String("covariance.fast_mcd"))
    # HDBSCAN store_centers (hdbscan/impl/centers.mojo): its existing lane keeps both kinds of center
    _matched(String("identity.x-cluster-hdbscan-epsilon"))


def test_neighbors_manifold_intermediates() raises:
    # lane w530-t16: task T16's intermediates (their arms: umap/sabotage/c_graph_knn_sigmas_are_rhos.patch,
    # hdbscan/sabotage/c_mst_*.patch, x_decomp/sabotage/c_pca_factor_rows_doubled.patch): UMAP's _knn_indices,
    # _knn_dists, _sigmas, _rhos in the options lane's state digest; HDBSCAN's minimum_spanning_tree_ in the epsilon
    # lane's; IncrementalPCA's get_covariance / get_precision (hand-derived answers) and PCA's in the whiten lane
    _matched(String("identity.x-decomp-umap-options"))
    _matched(String("identity.x-cluster-hdbscan-epsilon"))
    _matched(String("identity.x-decomp-ipca.covariance"))
    _matched(String("identity.x-decomp-ipca.precision"))
    _matched(String("identity.pca-whiten"))
    # audit w530-t16a: the two lanes that judge the attributes' VALUES (expect_attributes, worked by hand on the square
    # fixture): the sigmas-are-rhos arm reads _sigmas [3.66, 3.66, 4.55] for [1, 1, 1], the MST arm the tree's `from`
    # column [1, 2] for [0, 0]; both answers WRONG, beside the digests above
    _matched(String("identity.x-decomp-umap-graph-knn"))
    _matched(String("identity.x-cluster-hdbscan-mst"))
    # neighbors.sort_graph_by_row_values on THE segmented row sort (x_neighbors/sabotage/c_row_sort_ties_reversed.patch):
    # its verify test on a CSR graph with two ties (audit w530-t16a: the function takes a sparse graph only)
    _matched(String("identity.fn-neighbors-sort-graph-by-row-values"))
