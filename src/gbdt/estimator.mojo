# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The callable surface over the GBDT fit.

**Why this file exists.** `gbdt/train.mojo` already has `train` and
`predict_floats`, and neither is callable from outside this repository:
they take and return `List[Float32]` and a `TrainedModel`, so every existing
caller is a check or a benchmark that built its own lists in Mojo.

Nothing here is an implementation. `gbdt/` implements the CatBoost reference and is governed by COPY, DO
NOT IMPROVE; this file is host-side policy in the same category as
`checks/`, following `neighbors/estimator.mojo` and `cluster/estimator.mojo`
-- including their convention that data crosses as raw pointers plus lengths
so a CPython extension can pass buffer addresses straight through.

THE POLICY CHOICES
------------------

1. **THE MODEL CROSSES AS ITS OWN TEXT, NOT AS A HANDLE.** `fit` returns the
   string `gbdt/models/model_text.mojo` writes and `predict` takes that string
   back. The alternative -- an integer handle into a table of live
   `TrainedModel`s on this side -- would put object lifetime across the
   CPython boundary, where nothing in this repository can check it, and would
   make a leak invisible. The text format is already gated: `check-model-io`
   trains, saves, loads, and requires BIT-IDENTICAL predictions from both the
   host apply and the device evaluator, then proves five sabotages turn it
   red. Reusing it means the boundary inherits that gate instead of needing a
   new one.

   IT USED TO COST A PARSE PER `predict` CALL, and it was measured
   (lane/infer-speed-trees, 2026-09-17: 34 ms of a 100 ms call for a
   1000-tree model on an RTX 4090). The cached parse this paragraph asked
   for is `gbdt/resident_model.mojo` (DEVIATION 2980): the Python wrapper
   hands the text to `gbdt_resident_prepare` once, keyed on the text's
   sha256, and every later `predict` goes through the handle; the text is
   still what crosses at `fit`, what `save` writes and what a binary
   without the entry point applies through `gbdt_predict` below. The handle
   table is not slipped in quietly: it is one process-wide registry with
   named lifetime rules (released on refit, released with the instance,
   never pickled), the same shape as the forests' and the k-NN index's.

   Floats in that text are written as `<decimal>/<hex bits>` and read back
   from the HEX, because `String(Float32)` on this toolchain returns a
   one-ULP-wrong value for 0.46% of float32 values. A model that round-tripped
   through decimal alone would predict differently after a save.

2. **THE ARRAYS ARE COPIED INTO `List`s.** `train` takes `List[Float32]`, so
   `x`, `y` and the weights are read out of the caller's buffers into owned
   lists here -- as one flat memcpy per array since 2026-08-26; the
   per-element append loops that stood here were ~70 ms per 1M x 28 rows,
   all inside the timed fit. At 800k x 100 it is still 80 million float
   reads before any device work starts, a real cost on the fixed-cost side
   of `ms/tree = a + b*rows`, and it is stated rather than absorbed;
   removing the copy itself means teaching `train` to take pointers, which
   is a change to a implemented file's signature and belongs in its own session.

3. **PREDICTIONS ARE RAW APPROXES FOR EVERY LOSS**, as `train`'s docstring
   says and as their `predict` without a `prediction_type` does. A Logloss
   caller applies the sigmoid, a Poisson caller applies `exp`. This file does
   not guess which the caller wanted, because guessing would make the number
   this repository benchmarks a different number from the one it returns.
"""

from gbdt.targets.pfound_metric import PFoundMetric
from gbdt.targets.ranking_options import DEFAULT_NDCG_CUTOFF
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_plan import DevicePlan, plan_for_single
from ensemble.instruments import StageTimes as HostStageTimes
from std.memory import unsafe_memcpy
from std.math import isfinite
from core.device_scan import device_first_nonfinite

from gbdt.models.model_text import load_model_text, model_text
from gbdt.options.catboost_options import (
    SCORE_FUNCTION_COSINE,
    TCatFeatureParams,
)
from gbdt.methods.doc_parallel_boosting import (
    fit_two_level_feature_freq_tree,
    model_approx_dim,
)
from gbdt.models.combination_map import TCombinationCtrs
from gbdt.models.tensor_ctr_value_table import (
    device_bins_for_borders,
    device_float_extremes,
    device_uniform_ctr_borders,
    fit_feature_freq_tensor_candidate_device,
    TFeatureFreqThere,
    feature_freq_base_words,
    stage_tensor_candidate_there,
)
from gbdt.trees_gbdt_fit_run import (
    GBDT_FF_CODES, GBDT_FF_NONFINITE, gbdt_ff_constant_text, gbdt_ff_sparse_text,
)
from core.fold_x_device import fold_x_fill
from gbdt.data.cat_code_scan import cat_column_codes_device, cat_column_max_code
from gbdt.data.quantization import one_hot_grid_borders, one_hot_grid_folds
from gbdt.models.oblivious_model import TBinarySplit
from gbdt.models.ctr_value_table import dense_category_code, TCtrValueTable
from gbdt.ctrs.ctr_binarization import (
    BORDER_SELECTION_UNIFORM,
    TBinarizationOptions,
    compute_ctr_borders,
)
from gbdt.options.overfitting_detector_options import (
    load_overfitting_detector_options,
)
from gbdt.overfitting_detector.overfitting_detector import od_type_name
from gbdt.models.model_text import load_model_text
from gbdt.methods.leaves_estimation.doc_parallel_leaves_estimator import (
    DEVICE_LEAF_PARTITION,
)
from gbdt.methods.greedy_subsets_searcher.greedy_search_helper import (
    SYM_GROUP_WIDTH_2581,
)
from gbdt.gpu_data.sym_feat_switches import GBDT_QUANT_DEVICE
from gbdt.train import (
    BORROW_X_COLUMNS,
    TrainedModel,
    _rows_to_device_columns,
    model_input_features,
    predict_floats,
    predict_multi_linked_into,
    predict_capture_linked_into,
    train,
)
from gbdt.models.kernel.resident_link import (
    LINK_RAW, LINK_SIGMOID, LINK_SOFTMAX, LINK_EXP, LINK_LOG_SOFTMAX, LINK_CLASS_SOFTMAX, LINK_CLASS_CODES, LINK_LOG_PAIR,
    LINK_APPLY, LINK_RAW_TWICE, LINK_LOG_PAIR_TWICE, LINK_CLASS_BINARY, LINK_CLASS_PINNED, LINK_CLASS_OVA,
    LINK_LOG_SIGMOID, LINK_LOG_PINNED,
)
from core.fit_loop_clock import FitLoop
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import TSplitConstraints
from gbdt.options.stage_options import GbdtStageOptions


def gbdt_fit_two_level_feature_freq(
    ctx: DeviceContext,
    x: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    y: MutPointer[Float32, MutUntrackedOrigin],
    sample_weight: MutPointer[Float32, MutUntrackedOrigin],
    n_weights: Int,
    sources: MutPointer[UInt32, MutUntrackedOrigin],
    n_sources: Int,
    learning_rate: Float32 = Float32(0.03),
    l2_leaf_reg: Float32 = Float32(3.0),
    random_seed: UInt64 = UInt64(0),
    # The fit's device plan, read once at the binding entry.
    device_plan: DevicePlan = plan_for_single(),
) raises -> String:
    """Explicit two-level FeatureFreq fit for dense categorical inputs.

    Source columns are dense category codes and remain one-hot model prefix
    columns. Non-source columns are ordinary numeric candidates quantized on
    a deterministic Uniform-3 grid. Optional non-negative row weights affect
    both split scores and leaf estimation. This separate entry cannot alter
    the ordinary GBDT fit.
    """
    if n_rows < 1 or n_features < 2 or n_sources < 2:
        raise Error("two-level FeatureFreq fit needs rows and two sources")
    if n_weights != 0 and n_weights != n_rows:
        raise Error("two-level FeatureFreq weights must be empty or per-row")
    # (lane w1179) THE ROWS GO UP ONCE AND STAY THERE: the raw columns, the
    # bins, the packed index, the targets and the weights are device buffers
    # from here to the leaves, and what comes home is the fitted model's (the
    # grids, the count tables, the splits, the leaves). Before, every column's
    # bins, each level's learn values and bins came home and went up again.
    # An address below 0 names a slot (core/fold_x_device.mojo): X's rows
    # ROW-MAJOR, laid out column-major on the device; the targets and the
    # weights copied device to device. A caller's own columns are column-major.
    var d_x: DeviceBuffer[DType.float32]
    if Int(x) < 0:
        d_x = _rows_to_device_columns(ctx, x, Int(x), n_rows, n_features)
    else:
        d_x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
        ctx.enqueue_copy(dst_buf=d_x, src_ptr=x)
    # (the refusals below are the caller's tests of host rows, in their words
    # and order: gbdt/trees_gbdt_fit_run.mojo `gbdt_feature_freq_check`)
    if device_first_nonfinite(ctx, d_x, n_rows * n_features) >= 0:
        raise Error(String(GBDT_FF_NONFINITE))
    var source_ids = List[Int]()
    var seen_source = List[Bool]()
    seen_source.resize(n_features, False)
    for i in range(n_sources):  # small-loop(n_sources: source feature ids): validates the caller's few source column ids, no row data
        var source = Int(sources.unsafe_load(i))
        if source < 0 or source >= n_features or seen_source[source]:
            raise Error("two-level FeatureFreq source is invalid or duplicated")
        seen_source[source] = True
        source_ids.append(source)

    # lane cpu4-gbdt: every per-row step of the column build runs ON THE
    # DEVICE, one feature at a time: a source column's dense-code scan
    # (`cat_column_codes_device`, which validates, maxes and density-checks
    # there; its codes ARE the column's bins), and a numeric column's
    # extremes (constancy and the Uniform-3 grid,
    # `device_uniform_ctr_borders`, `compute_ctr_borders`' words) and bins
    # (`device_bins_for_borders`), each written into its column of `d_bins`.
    var grid = TBinarizationOptions(BORDER_SELECTION_UNIFORM, 3)
    var x_ptr = rebind[MutPointer[Float32, MutUntrackedOrigin]](d_x.unsafe_ptr())
    var d_bins = ctx.enqueue_create_buffer[DType.uint32](
        n_rows * (n_features + 1)
    )
    var top_code = List[Int](length=n_features, fill=0)
    for i in range(n_sources):  # small-loop(n_sources: the source columns, in the caller's order: whose refusal comes first)
        var f = source_ids[i]
        var column = d_x.create_sub_buffer[DType.float32](f * n_rows, n_rows)
        var ext = device_float_extremes(ctx, column, n_rows)
        var high = ext[1]
        var bins_view = d_bins.create_sub_buffer[DType.uint32](f * n_rows, n_rows)
        if ext[0] < Float32(0.0):
            raise Error(String(GBDT_FF_CODES))
        # (codes at or past the row count cannot all be present: refused
        # before the scan makes a mark for each)
        if not (high >= Float32(1.0) and Float64(high) < Float64(n_rows)):
            _ = cat_column_max_code(
                ctx, x_ptr.unsafe_offset(f * n_rows), n_rows, f, True,
                String(GBDT_FF_CODES),
            )
            raise Error(gbdt_ff_sparse_text(f, Int(high)))
        var scan = cat_column_codes_device(
            ctx, x_ptr.unsafe_offset(f * n_rows), n_rows, f, bins_view, True,
            String(GBDT_FF_CODES),
        )
        if scan.first_absent >= 0:
            raise Error(gbdt_ff_sparse_text(f, scan.max_code))
        top_code[f] = scan.max_code
    var folds = List[Int]()
    var one_hot = List[Bool]()
    var borders = List[List[Float32]]()
    for f in range(n_features):  # driver-loop: over the feature columns
        if seen_source[f]:
            # (audit w1070a) the one-hot grid's one body (gbdt/data/quantization.mojo): one border a category, so a
            # code past the fitted ones has a bin of its own; the folds are the ones they were (max_code + 1)
            folds.append(one_hot_grid_folds(top_code[f] + 1))
            one_hot.append(True)
            borders.append(one_hot_grid_borders(top_code[f] + 1))
            continue
        var d_col = d_x.create_sub_buffer[DType.float32](f * n_rows, n_rows)
        # constancy is equal extremes (the host walk's "some value
        # differs from the first"); a non-constant column's Uniform-3
        # grid is `compute_ctr_borders`' words
        var ext = device_float_extremes(ctx, d_col, n_rows)
        if ext[0] == ext[1]:
            raise Error(gbdt_ff_constant_text(f))
        var feature_borders = device_uniform_ctr_borders(
            ctx, d_col, n_rows, grid
        )
        var made = device_bins_for_borders(ctx, d_col, n_rows, feature_borders)
        ctx.enqueue_copy(
            dst_buf=d_bins.create_sub_buffer[DType.uint32](f * n_rows, n_rows),
            src_buf=made.create_sub_buffer[DType.uint32](0, n_rows),
        )
        folds.append(len(feature_borders))
        one_hot.append(False)
        borders.append(feature_borders^)
    var d_y = ctx.enqueue_create_buffer[DType.float32](n_rows)
    fold_x_fill(ctx, d_y, Int(y), n_rows)
    if device_first_nonfinite(ctx, d_y, n_rows) >= 0:
        raise Error("mojolearn: y must be finite with one value per row")
    var d_w = Optional[DeviceBuffer[DType.float32]](None)
    if n_weights != 0:
        var weights = ctx.enqueue_create_buffer[DType.float32](n_rows)
        fold_x_fill(ctx, weights, Int(sample_weight), n_rows)
        d_w = Optional(weights^)

    # the FeatureFreq tensor candidate, fitted on the device (lane
    # cpu4-gbdt): table counts, learn values, Uniform-3 borders and bins
    var d_words = feature_freq_base_words(
        ctx, d_bins, n_rows, folds, one_hot, grid.border_count
    )
    var there = TFeatureFreqThere(d_x^, d_bins^, d_words^, n_rows, n_features)
    var no_quantized = ctx.enqueue_create_buffer[DType.uint32](1)
    var no_rows = List[Float32]()
    var candidate = fit_feature_freq_tensor_candidate_device(
        ctx, no_rows, n_rows, n_features, source_ids^, List[TBinarySplit](),
        no_quantized, 0, Float32(0.0), Float32(1.0), grid,
        Optional[TFeatureFreqThere](there.copy()),
    )
    _ = no_quantized^
    var initial = stage_tensor_candidate_there(
        ctx, folds, one_hot, candidate^, grid.border_count, there
    )
    var fitted = fit_two_level_feature_freq_tree(
        ctx, initial, no_rows, no_rows, no_rows, List[UInt32](),
        List[List[UInt32]](), folds, one_hot,
        borders, n_rows, n_features, grid,
        learning_rate=learning_rate, l2_leaf_reg=l2_leaf_reg,
        random_seed=random_seed,
        device_plan=device_plan,
        y_there=Optional[DeviceBuffer[DType.float32]](d_y^),
        w_there=d_w^,
    )
    _ = there^  # every launch of the fit read its buffers up to here
    var nan_treatment = List[Int]()
    nan_treatment.resize(len(fitted.fold_counts), 0)
    var trained = TrainedModel(
        fitted.model.copy(), fitted.fold_counts.copy(), fitted.one_hot.copy(),
        fitted.borders.copy(), nan_treatment^, List[Float64](), List[Float64](),
        0, False, 0, List[TCtrValueTable](), fitted.registry.copy(),
        TCombinationCtrs(),
    )
    return model_text(trained)

#: `gbdt_predict_multi`'s transform, following their `EPredictionType`
#: (`libs/model/eval_processing.h:186-226`). `RAW` is their `RawFormulaVal`,
#: `SOFTMAX` their `Probability` for a multi-output model, `SIGMOID` their
#: `MultiProbability`.
comptime PREDICT_RAW = 0
comptime PREDICT_SOFTMAX = 1
comptime PREDICT_SIGMOID = 2
#: (lanes w1057, w1067) the log of PREDICT_SOFTMAX's probabilities: the learner's own MultiClass model, its last class
#: held at 0 (LINK_LOG_PINNED). The resident predict's word 3 is another transform
comptime PREDICT_LOG_PINNED = 3
#: (lane w520-s4a) the exponential link (HistGradientBoostingRegressor(loss='poisson')), and THE CAPTURE WORDS of the
#: mode: bits 0-3 the link (RAW, SOFTMAX, SIGMOID, EXP), bits 4-7 the capture (gbdt/methods/doc_parallel_boosting.mojo
#: PREDICT_CAPTURE_STAGED 1, PREDICT_CAPTURE_PER_TREE 2; 0 the ordinary predict), bits 8 and up the stage count:
#: `predict_capture_linked_into`, rows x (stages x width) row-major. The host image decodes the same words
#: (gbdt/mojolearn_gbdt_host_run.mojo `gbdt_predict_multi_run`).
comptime PREDICT_EXP = 4
#: (lane w520-s4a) the scikit-learn classes' device links; (lane w1067) those of a classifier of three classes or more
#: read a model of one score column a class, none held at 0: predict_log_proba (5), predict_proba (6: the softmax over
#: the model's columns as they are; the word was the raw scores with the last class's fixed 0 appended, which is now
#: PREDICT_RAW itself) and predict's int32 codes in the 4-byte words (7). 8: a binary model's predict_log_proba
comptime PREDICT_LOG_SOFTMAX = 5
comptime PREDICT_CLASS_SOFTMAX = 6
comptime PREDICT_CLASS_CODES = 7
comptime PREDICT_LOG_PAIR = 8
#: (lane w520-s4a) apply: float64 leaf nodes, one a tree (gbdt/models/kernel/resident_link.mojo LINK_APPLY)
comptime PREDICT_APPLY = 9
#: (audit w1049a) an exponential-loss classifier's twice the raw score, and the log pair at it
#: (gbdt/models/kernel/resident_link.mojo LINK_RAW_TWICE, LINK_LOG_PAIR_TWICE)
comptime PREDICT_RAW_TWICE = 10
comptime PREDICT_LOG_PAIR_TWICE = 11
#: (lane w1057) GradientBoosting's predict of a classification loss, the class code as one float32 (LINK_CLASS_*), and
#: the log of a MultiClassOneVsAll model's probabilities (LINK_LOG_SIGMOID): the last word PREDICT_LINK_MASK holds
comptime PREDICT_CLASS_BINARY = 12
comptime PREDICT_CLASS_PINNED = 13
comptime PREDICT_CLASS_OVA = 14
comptime PREDICT_LOG_SIGMOID = 15
#: The newest link of the table above; a new link is named here. All sixteen words of the mask are taken: a seventeenth
#: (16) would be read as link 0 with capture 1, the raw scores staged. `gbdt_predict_multi` asserts it at compile time;
#: widen the mask, the two shifts below, gbdt/gbdt_member.mojo `_captured` and the host's decode
#: (gbdt/mojolearn_gbdt_host_run.mojo `gbdt_predict_multi_run`) together.
comptime PREDICT_LAST_LINK = PREDICT_LOG_SIGMOID
comptime PREDICT_LINK_MASK = 15
comptime PREDICT_CAPTURE_SHIFT = 4
comptime PREDICT_STAGES_SHIFT = 8


@fieldwise_init
struct GbdtFitParams(Copyable, Movable):
    """Everything `train` takes that is not an array.

    Their spellings where they have one; this struct exists so the CPython
    binding's flat parameter list is unpacked ONCE, here, rather than at
    every call site.

    NOT `ImplicitlyCopyable`, and `class_weights` is why: a `List[Float32]`
    field cannot synthesize an implicit copy constructor, so the struct
    cannot either. Copies are explicit at the call sites instead, which is
    the right way round for a field that owns a heap allocation.
    """

    var border_count: Int
    var n_estimators: Int
    var max_depth: Int
    var learning_rate: Float32
    var l2_leaf_reg: Float32
    var random_seed: UInt64
    var score_function: Int
    var loss: String
    var loss_alpha: Float32
    var loss_q: Float32
    var loss_delta: Float32
    var loss_variance_power: Float32
    var loss_border: Float32
    var leaf_estimation_iterations: Int
    var leaf_estimation_method: Int
    var bootstrap_type: String
    var bagging_temperature: Float32
    var subsample: Float32
    #: their `TOverfittingDetectorOptions`, UNRESOLVED. An empty
    #: `od_type` and a negative `od_pvalue` / `od_wait` are their
    #: `options.Has(...)` returning false, and
    #: `load_overfitting_detector_options` is what turns the three into a
    #: detector type -- `od_wait` alone means Iter, `od_pvalue` alone
    #: means IncToDec, neither means None.
    var od_type: String
    var od_pvalue: Float64
    var od_wait: Int
    #: their `use_best_model`, TRI-STATE: -1 unset (on when there is an
    #: eval set with a non-constant target), 0 off, 1 on.
    var use_best_model: Int
    #: their `best_model_min_trees`, default 1 (`output_file_options.cpp:77`)
    var best_model_min_trees: Int
    #: their `ENanMode` spelling -- "Min", "Max" or "Forbidden".
    #: `data_processing_options.cpp:26` defaults it to Min, and so does
    #: `train`. Forbidden RAISES on a NaN rather than binning it, which is
    #: their behavior and not a validation nicety.
    var nan_mode: String
    #: their `random_strength` (`oblivious_tree_options.cpp:17`), CatBoost
    #: default 1.0 and OURS 0.0 -- `train`'s own default, kept here so the
    #: binding does not quietly disagree with the function it calls. On the
    #: GREEDY searcher the noise cancels in the gain
    #: (`compute_scores.cu:84-134`) so a non-zero value moves only float
    #: rounding; it is a real knob on the pointwise searcher.
    var random_strength: Float32
    #: `TDocParallelObliviousTreeSearcher` instead of the greedy subsets
    #: searcher. Both are CatBoost's.
    var use_pointwise_searcher: Bool
    #: their `border_build_max_samples`, the subsample the BORDER SEARCH
    #: runs on, default 200000 (`data_processing_options.cpp:37`). 0 means
    #: "every row", which is `train`'s documented restore.
    var border_build_max_samples: Int
    #: their `permutation_count` (`boosting_options.cpp:16`), -1 UNSET so
    #: `UpdateGpuSpecificDefaults` resolves it. Only the CTR path reads it.
    var permutation_count: Int
    #: their estimation permutation (`doc_parallel_boosting.h:101-103`),
    #: -1 UNSET meaning `permutation_count - 1`. Only the CTR path reads it.
    var ctr_estimation_permutation_id: Int
    #: their `boost_from_average`, tri-state exactly as `train` takes it:
    #: -1 is their unset option, resolved by the implementation of
    #: `AdjustBoostFromAverageDefaultValue` inside `train`; 0/1 explicit.
    var boost_from_average: Int
    #: their `class_weights` (`data_processing_options.cpp:52`), EMPTY for
    #: none. Multiplied into the row weight, not substituted for it
    #: (`target/data_providers.cpp:168`). One entry per class slot; `train`
    #: raises if the length disagrees with the label set.
    var class_weights: List[Float32]
    #: their `grow_policy` spelling -- "SymmetricTree", "Depthwise" or
    #: "Lossguide" (`oblivious_tree_options.cpp:23`); empty is the default
    #: SymmetricTree. DEVIATION 259.
    var grow_policy: String
    #: their `max_leaves`, -1 UNSET (`IsDefault()`): `1 << depth` for every
    #: policy but Lossguide, 31 under Lossguide (`catboost_options.cpp:
    #: 993-1001`, `oblivious_tree_options.cpp:24`). Read under Lossguide
    #: only; any other policy refuses a value that is not `1 << depth`.
    var max_leaves: Int
    #: their `min_data_in_leaf`, default 1 (`oblivious_tree_options.cpp:
    #: 25`); live under Depthwise and Lossguide, refused at any other value
    #: under SymmetricTree, where CatBoost discards it.
    var min_data_in_leaf: Int
    #: -1 disabled; otherwise minimum non-symmetric selected-score improvement.
    var min_split_gain: Float64
    #: -1 disabled; minimum weighted scalar Hessian under Newton scores.
    var min_child_hessian: Float64
    #: Numeric per-tree feature fraction, independent portable sampling stream.
    var feature_fraction: Float64
    #: their `feature_border_type` spelling (`data_processing_options.cpp:
    #: 15`, default GreedyLogSum); empty is the default. The float columns'
    #: border search, `gbdt/grid_creator/binarization.mojo`.
    var feature_border_type: String
    #: their `boosting_type` (`boosting_options.cpp:16`), "Plain" or
    #: "Ordered", RESOLVED by the caller (lane/catboost-parity)
    var boosting_type: String
    #: `fold_len_multiplier` (`boosting_options.cpp:11`, default 2.0)
    var fold_len_multiplier: Float64
    #: `fold_permutation_block` (`boosting_options.cpp:12`), 0 unset
    var fold_permutation_block: Int
    #: their `max_ctr_complexity` (`cat_feature_options.cpp:231`): how many
    #: features one combination may hold. 1 builds none, and the fit is then
    #: the fused per-tree path; above 1 the trees mint feature combinations
    #: (`gbdt/methods/tree_ctr_search.mojo`). Only a fit with CTR
    #: categorical columns reads it. RESOLVED by the caller: the public
    #: default is CatBoost's 4 (Andrew, 2026-11-25), and 1 where this
    #: implementation grows no combinations (the fit door's `gbdt_config`).
    var max_ctr_complexity: Int
    #: (lane w1089g) `simple_ctr` and `combinations_ctr` as words
    #: (`gbdt/options/ctr_descriptions.mojo`), empty for the defaults
    var ctr_words: String


@fieldwise_init
struct GbdtFitResult(Movable):
    """What a fit produces besides the model.

    THE LOSS CURVES ARE NOT DECORATION. `test_losses` is the series the
    overfitting detector stopped on, and without it a caller cannot tell a
    model that stopped early from one that ran out of iterations, nor see
    the shape that made it stop. Their `TMetricsAndTimeLeftHistory` carries
    the same two curves out of `TrainModel` for the same reason.

    `best_iteration` is the ERROR tracker's best (`error_tracker.h:73-75`),
    not the min-trees tracker's, so with `best_model_min_trees` above it
    the returned ensemble holds MORE trees than `best_iteration + 1`.
    """

    var text: String
    var best_iteration: Int
    var stopped_early: Bool
    var learn_losses: List[Float64]
    var test_losses: List[Float64]
    #: the boosting loop's executed rounds and its time (`fit_loop_`,
    #: core/fit_loop_clock.mojo; lane ab-loop-mode)
    var fit_loop: FitLoop
    #: the notice words of a scorer that decided when the fit stops
    #: (`TrainedModel.notices`)
    var notices: List[Float64]


def gbdt_fit(
    ctx: DeviceContext,
    x: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    y: MutPointer[Float32, MutUntrackedOrigin],
    weights: MutPointer[Float32, MutUntrackedOrigin],
    n_weights: Int,
    cat_flags: MutPointer[UInt32, MutUntrackedOrigin],
    n_flags: Int,
    eval_x: MutPointer[Float32, MutUntrackedOrigin],
    eval_y: MutPointer[Float32, MutUntrackedOrigin],
    n_eval_rows: Int,
    params: GbdtFitParams,
    # the pool's grouping as run lengths in row order (`train`'s
    # `group_sizes`); empty means no `group_id`
    group_sizes: List[UInt32] = List[UInt32](),
    # the caller's PairLogit pairs; all empty to generate them (`train`'s
    # `pair_winners`, `pair_losers`, `pair_weights`)
    pair_winners: List[UInt32] = List[UInt32](),
    pair_losers: List[UInt32] = List[UInt32](),
    pair_weights: List[Float32] = List[Float32](),
    # MultiRMSE's target dimension (`train`'s `target_dim`): `y` then holds
    # `target_dim` DIM-MAJOR planes of `n_rows`; 1 for every other loss
    target_dim: Int = 1,
    # lane/apple-fast-sym-feat: `x` is ROW-MAJOR (`gbdt_fit_rowmajor`);
    # served only under `GBDT_QUANT_DEVICE`, raw float columns only
    x_row_major: Bool = False,
    # THE FOLD X WORD (lane vdf-scope-trees4): `train`'s `x_word`; a
    # negative word names the x_prep store slot holding the row-major rows
    # (then `x` is unread); 0 = the rows are at `x`.
    x_word: Int = 0,
    # The fit's device plan, read once at the binding entry (one device by
    # default); `train` hands it to every tree searcher.
    device_plan: DevicePlan = plan_for_single(),
    eval_group_sizes: List[UInt32] = List[UInt32](),
    # the ranking eval metric's NDCG cutoff (`eval_at`), handed to `train`
    eval_at: Int = DEFAULT_NDCG_CUTOFF,
    # the fit's split constraints (`train`'s `split_constraints`): empty, or
    # the one `TSplitConstraints` the binding entry read from the request
    split_constraints: List[TSplitConstraints] = List[TSplitConstraints](),
    # the scikit-learn classes' stage options (`train`'s `stage_options`)
    stage_options: List[GbdtStageOptions] = List[GbdtStageOptions](),
    # the held-out metric of a ranking fit under eval_metric (`train`'s `eval_pfound`)
    eval_pfound: Optional[PFoundMetric] = None,
    # THE TARGETS IN A SLOT (lane w1090d): `train`'s `y_word`; a negative word
    # names the slot that holds them, row by row (then `y` is unread)
    y_word: Int = 0,
    # the row weights in a slot the same way (audit w1090da): `train`'s
    # `w_word` (then `weights` is unread; `n_weights` is still the row count)
    w_word: Int = 0,
    # THE HELD-OUT ROWS AND THEIR TARGETS IN SLOTS (lane w1179): `train`'s
    # `eval_x_word` and `eval_y_word`, row by row (then `eval_x` / `eval_y`
    # is unread; `n_eval_rows` is still their count)
    eval_x_word: Int = 0,
    eval_y_word: Int = 0,
) raises -> GbdtFitResult:
    """Fit and return the model as `model_text`, plus both loss curves.

    `x` is COLUMN-MAJOR, `[feature * n_rows + row]`, which is the layout
    `train` documents and the layout the quantizer walks.

    `cat_flags` holds one word per feature, or is unread when `n_flags` is
    zero:

        bit 0   this column is CATEGORICAL (dense codes 0..k-1)
        bit 1   this column is ONE-HOT (equality splits, no border search)

    Those are the two `List[Bool]`s `train` takes. They arrive packed
    because the binding's parameter budget is arity-limited and a second
    address is cheaper than a second list.

    `n_weights` of 0 means unit weights and `weights` is never read, the
    same contract `kmeans_fit` has for its weight pointer.

    `eval_x` is COLUMN-MAJOR over `n_eval_rows` rows and the SAME
    `n_features` columns, and `eval_y` its target. `n_eval_rows == 0`
    means no held-out set and neither pointer is read -- the same contract
    the weights have. The held-out rows are quantized inside `train`,
    against the borders that fit built, which is the only place they can
    be.
    """
    if n_rows <= 0:
        raise Error("gbdt_fit: n_rows must be positive")
    if n_features <= 0:
        raise Error("gbdt_fit: n_features must be positive")
    if n_weights != 0 and n_weights != n_rows:
        raise Error(
            "gbdt_fit: n_weights must be 0 or n_rows, got "
            + String(n_weights)
        )
    if n_flags != 0 and n_flags != n_features:
        raise Error(
            "gbdt_fit: n_flags must be 0 or n_features, got "
            + String(n_flags)
        )
    if n_eval_rows < 0:
        raise Error(
            "gbdt_fit: n_eval_rows must not be negative, got "
            + String(n_eval_rows)
        )

    # one flat resize + memcpy per array; the unreserved append loops this
    # replaces were ~70 ms per 1M x 28 rows of bounds-checked
    # doubling-and-copying appends (~2.5 ns each), all inside the timed
    # fit -- the same swap `train`'s column build made
    # (`gbdt/train.mojo:885`). Same bytes in the same order: the caller's
    # buffer is already the column-major layout `train` takes.
    # DEVIATION 2510 -- host-stamped entry table (MOJOLEARN_STAGE_TIMES=1).
    var host_times = HostStageTimes()
    var t_entry = host_times.start()
    var t_phase = host_times.start()
    var n_x = n_rows * n_features
    var xs = List[Float32]()
    # DEVIATION 2550 (the only path; the host-copy arm is gone): the
    # caller's buffer goes to `train` as a pointer and is never copied
    # here. The binding holds the Python array for the length of the call
    # (its docstring).
    var x_borrow = Optional[MutPointer[Float32, MutUntrackedOrigin]](x)
    _ = n_x
    if target_dim < 1:
        raise Error(
            "gbdt_fit: target_dim must be positive, got " + String(target_dim)
        )
    var ys = List[Float32]()
    if y_word >= 0:
        ys.resize(n_rows * target_dim, Float32(0.0))
        unsafe_memcpy(dest=ys.unsafe_ptr(), src=y, count=n_rows * target_dim)

    var cats = List[Bool]()
    var one_hot = List[Bool]()
    if n_flags != 0:
        for f in range(n_features):  # small-loop(n_features: per-feature option flags): decodes one flag word per feature, no row data
            var w = cat_flags.unsafe_load(f)
            cats.append((w & UInt32(1)) != UInt32(0))
            one_hot.append((w & UInt32(2)) != UInt32(0))

    # THEIR PRODUCT (`target/data_providers.cpp:168`): the row weight and
    # the class weight multiply. `n_weights == 0` means unit weights and
    # `weights` is never read, the same contract `kmeans_fit` has.
    var ws = List[Float32]()
    if n_weights != 0 and w_word >= 0:
        ws.resize(n_rows, Float32(0.0))
        unsafe_memcpy(dest=ws.unsafe_ptr(), src=weights, count=n_rows)

    var eval_xs = List[Float32]()
    var eval_ys = List[Float32]()
    if n_eval_rows != 0 and eval_x_word >= 0:
        var n_ex = n_eval_rows * n_features
        eval_xs.resize(n_ex, Float32(0.0))
        unsafe_memcpy(dest=eval_xs.unsafe_ptr(), src=eval_x, count=n_ex)
    if n_eval_rows != 0 and eval_y_word >= 0:
        # MultiRMSE: `target_dim` DIM-MAJOR planes, as `y`
        eval_ys.resize(n_eval_rows * target_dim, Float32(0.0))
        unsafe_memcpy(dest=eval_ys.unsafe_ptr(), src=eval_y, count=n_eval_rows * target_dim)

    # `TOverfittingDetectorOptions::Load` (`:24-40`), which is where the
    # detector TYPE comes from when the caller named only a wait or only a
    # p-value.
    var od = load_overfitting_detector_options(
        params.od_type, params.od_pvalue, params.od_wait
    )

    # `max_ctr_complexity` above 1: the default categorical options with
    # that complexity. At 1 the list stays empty and `train` takes
    # `TCatFeatureParams.default()` itself, the same call as before.
    var cat_params = List[TCatFeatureParams]()
    # (lane w1089g) and `simple_ctr` / `combinations_ctr`, when given.
    if params.max_ctr_complexity != 1 or params.ctr_words != "":
        cat_params.append(
            TCatFeatureParams.of_words(params.ctr_words, params.max_ctr_complexity)
        )

    host_times.stop_host("gbdt_fit_host_copy_in", t_phase)
    t_phase = host_times.start()
    var tm = train(
        ctx, xs, ys, n_rows, n_features,
        border_count=params.border_count,
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        learning_rate=params.learning_rate,
        l2_leaf_reg=params.l2_leaf_reg,
        one_hot=one_hot,
        random_seed=params.random_seed,
        score_function=params.score_function,
        cat_features=cats,
        cat_feature_params=cat_params,
        sample_weight=ws,
        loss=params.loss,
        loss_alpha=params.loss_alpha,
        loss_q=params.loss_q,
        loss_delta=params.loss_delta,
        loss_variance_power=params.loss_variance_power,
        loss_border=params.loss_border,
        leaf_estimation_iterations=params.leaf_estimation_iterations,
        leaf_estimation_method=params.leaf_estimation_method,
        bootstrap_type=params.bootstrap_type,
        bagging_temperature=params.bagging_temperature,
        subsample=params.subsample,
        eval_x_colmajor=eval_xs,
        eval_y=eval_ys,
        od_type=od_type_name(od.od_type),
        od_pvalue=od.auto_stop_p_value,
        od_wait=od.iterations_wait,
        use_best_model=params.use_best_model,
        best_model_min_trees=params.best_model_min_trees,
        nan_mode=params.nan_mode,
        random_strength=params.random_strength,
        use_pointwise_searcher=params.use_pointwise_searcher,
        border_build_max_samples=params.border_build_max_samples,
        permutation_count=params.permutation_count,
        ctr_estimation_permutation_id=params.ctr_estimation_permutation_id,
        boost_from_average=params.boost_from_average,
        class_weights=params.class_weights.copy(),
        grow_policy=params.grow_policy,
        max_leaves=params.max_leaves,
        min_data_in_leaf=params.min_data_in_leaf,
        min_split_gain=params.min_split_gain,
        min_child_hessian=params.min_child_hessian,
        feature_fraction=params.feature_fraction,
        feature_border_type=params.feature_border_type,
        boosting_type=params.boosting_type,
        fold_len_multiplier=params.fold_len_multiplier,
        fold_permutation_block=params.fold_permutation_block,
        x_borrow=x_borrow,
        x_row_major=x_row_major,
        x_word=x_word,
        group_sizes=group_sizes, eval_group_sizes=eval_group_sizes, eval_at=eval_at,
        pair_winners=pair_winners,
        pair_losers=pair_losers,
        pair_weights=pair_weights,
        target_dim=target_dim,
        device_plan=device_plan,
        split_constraints=split_constraints,
        stage_options=stage_options,
        eval_pfound=eval_pfound,
        y_word=y_word,
        w_word=w_word,
        eval_x_word=eval_x_word,
        eval_y_word=eval_y_word,
        eval_rows_there=n_eval_rows,
    )
    host_times.stop_host("gbdt_fit_train", t_phase)
    t_phase = host_times.start()
    var learn_losses = tm.losses.copy()
    var test_losses = tm.test_losses.copy()
    var text = model_text(tm)
    host_times.stop_host("gbdt_fit_model_text", t_phase)
    host_times.stop_host("gbdt_fit_total", t_entry)
    host_times.report()
    return GbdtFitResult(
        text^,
        tm.best_iteration,
        tm.stopped_early,
        learn_losses^,
        test_losses^,
        tm.fit_loop.copy(),
        tm.notices.copy(),
    )


# TOMBSTONE: MOJOLEARN_GBDT_QUANT_DEVICE (DELETE-EXPERIMENT, EXP:1303 NEUTRAL; prerequisite of a never-run Apple FAST card, rule g) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at a6d190efef.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_QUANT_DEVICE.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/restore-apple-fast-trees: opt-in arm back as it was, default off, Apple fast only; default path unchanged.
def gbdt_fit_row_major_available() -> Bool:
    """lane/apple-fast-sym-feat: whether this binary serves
    `gbdt_fit_rowmajor` (the device quantizer, `GBDT_QUANT_DEVICE`: every
    GPU image unless built with -D MOJOLEARN_GBDT_QUANT_DEVICE_OFF). The
    caller asks before handing a C-order array over as it is instead of
    transposing it on the host."""
    # TOMBSTONE: MOJOLEARN_GBDT_QUANT_DEVICE (DELETE-EXPERIMENT, EXP:1303 NEUTRAL; prerequisite of a never-run Apple FAST card, rule g) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at a6d190efef.
    # Restore: git apply experiments/removed/MOJOLEARN_GBDT_QUANT_DEVICE.patch; record in docs/TOMBSTONES.md.
    # RESTORED 2026-11-15 by lane/restore-apple-fast-trees: opt-in arm back as it was, default off, Apple fast only; default path unchanged.
    comptime if GBDT_QUANT_DEVICE:
        return True
    else:
        return False


def gbdt_per_round_paths() -> String:
    """Which side of each gbdt speed switch this binary compiled
    (DEVIATIONS 2550, 2551, 2580, 2581), for the benchmark's path line
    (CONTRIBUTING.md (Non-default paths))."""
    var out = String("2550_borrow_x=")
    comptime if BORROW_X_COLUMNS:
        out += "1"
    else:
        out += "0"
    out += " 2551_device_partition="
    comptime if DEVICE_LEAF_PARTITION:
        out += "1"
    else:
        out += "0"
    # MOJOLEARN_2580_LEVEL_QUANT deleted 2026-11-15 (expdel2-42-trees): the field stays 0.
    out += " 2580_level_quant=0"
    out += " 2581_group_width="
    comptime if SYM_GROUP_WIDTH_2581:
        out += "1"
    else:
        out += "0"
    return out^


def gbdt_model_dim(text: String) raises -> Int:
    """The model's approx dimension, so a caller can size its output.

    `1` for every single-dimensional loss; `numClasses - 1` for MultiClass,
    because the last class's approx is pinned at zero and is not stored.
    The Python wrapper reads this to decide the shape of `predict` and to
    recover `n_classes` as `dim + 1`.

    It costs a parse of the model text. That is the price of the
    handle-free boundary this file's header argues for, and it is paid once
    per `fit` rather than once per row.
    """
    return model_approx_dim(load_model_text(text).model)


def gbdt_predict_multi(
    ctx: DeviceContext,
    text: String,
    x: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    out_preds: MutPointer[Float32, MutUntrackedOrigin],
    mode: Int,
    start: Int = 0,
) raises -> Int:
    """Apply a MULTI-DIMENSIONAL model. Returns the width written.

    `out_preds` is ROW-MAJOR, `[row * width + k]`. `start` (lane w1072): the
    rows' own starting scores (`seed_cursor`'s), 0 none.

    `mode` picks the transform, following their `EPredictionType`:

      PREDICT_RAW      `dim` columns, the raw approxes -- their
                       `RawFormulaVal`, the contract every other predict
                       here has.
      PREDICT_SOFTMAX  `dim + 1` columns -- their `Probability` for a
                       multi-output model (`eval_processing.h:214-221`),
                       over ALL `numClasses` INCLUDING the pinned one
                       whose approx is zero. **MultiClass only.** That
                       last column is not padding; it is a real class, and
                       dropping it would renormalise over the wrong set.
      PREDICT_SIGMOID  `dim` columns -- their `MultiProbability`
                       (`:222-226`), an ELEMENTWISE sigmoid. **OneVsAll
                       only**, whose classes are independent and whose
                       columns therefore do NOT sum to one.

    THE MODEL TEXT DOES NOT RECORD THE LOSS, so this cannot choose between
    the last two itself -- the caller knows which loss it fitted and says
    so. That is deliberate rather than an omission: a model file that
    carried the loss would let a caller's `predict_proba` disagree with
    the loss they trained under, and the wrapper already has to remember
    it for other reasons.

    A ONE-DIMENSIONAL MODEL IS ACCEPTED at `PREDICT_RAW` and writes one
    column, so a caller that always routes through this entry point does
    not need to branch. The two probability modes raise on one dimension,
    because a two-class link is the plain sigmoid and belongs to Logloss,
    whose own `predict_proba` already does it.
    """
    comptime assert PREDICT_LAST_LINK <= PREDICT_LINK_MASK, (
        "a predict link past PREDICT_LINK_MASK is read as another link: widen the mask and both shifts, host and device"
    )
    if n_rows <= 0:
        raise Error("gbdt_predict_multi: n_rows must be positive")
    var tm = load_model_text(text)
    var dim = model_approx_dim(tm.model)
    var n_features = model_input_features(tm)

    # resize + memcpy, the same swap gbdt_fit made; the append loop this
    # replaces re-read the whole matrix element-wise on every predict
    var n_x = n_rows * n_features
    var xs = List[Float32]()
    xs.resize(n_x, Float32(0.0))
    unsafe_memcpy(dest=xs.unsafe_ptr(), src=x, count=n_x)

    # lane w520-s4a: the capture words (`PREDICT_CAPTURE_SHIFT`): the captured predict with its link, one pass over
    # the trees; a probability link needs a multi-dimensional model as below
    var capture = (mode >> PREDICT_CAPTURE_SHIFT) & PREDICT_LINK_MASK
    var link = mode & PREDICT_LINK_MASK
    if capture != 0 or link >= PREDICT_LOG_PINNED:
        var n_stages = mode >> PREDICT_STAGES_SHIFT
        if capture == 0:
            # a link of the whole model: the ordinary predict, its rows the link's one stage, no capture (lane w693:
            # it was a staged capture of one stage, which writes stage t after tree t, past the one-stage buffer)
            n_stages = 1
        if (link == PREDICT_SOFTMAX or link == PREDICT_SIGMOID or link == PREDICT_LOG_PINNED) and dim < 2:
            raise Error("gbdt_predict_multi: a probability mode needs a multi-dimensional model; this one has dim "
                + String(dim))
        var link_code = LINK_RAW
        if link == PREDICT_SOFTMAX:
            link_code = LINK_SOFTMAX
        elif link == PREDICT_SIGMOID:
            link_code = LINK_SIGMOID
        elif link == PREDICT_EXP:
            link_code = LINK_EXP
        elif link == PREDICT_LOG_SOFTMAX:
            link_code = LINK_LOG_SOFTMAX
        elif link == PREDICT_CLASS_SOFTMAX:
            link_code = LINK_CLASS_SOFTMAX
        elif link == PREDICT_CLASS_CODES:
            link_code = LINK_CLASS_CODES
        elif link == PREDICT_APPLY:
            link_code = LINK_APPLY
        elif link == PREDICT_LOG_PAIR:
            link_code = LINK_LOG_PAIR
        elif link == PREDICT_CLASS_BINARY:
            link_code = LINK_CLASS_BINARY
        elif link == PREDICT_CLASS_PINNED:
            link_code = LINK_CLASS_PINNED
        elif link == PREDICT_CLASS_OVA:
            link_code = LINK_CLASS_OVA
        elif link == PREDICT_LOG_SIGMOID:
            link_code = LINK_LOG_SIGMOID
        elif link == PREDICT_LOG_PINNED:
            link_code = LINK_LOG_PINNED
        elif link == PREDICT_RAW_TWICE:
            link_code = LINK_RAW_TWICE
        elif link == PREDICT_LOG_PAIR_TWICE:
            link_code = LINK_LOG_PAIR_TWICE
        elif link != PREDICT_RAW:
            raise Error("gbdt_predict_multi: unknown link " + String(link))
        return predict_capture_linked_into(ctx, tm, xs, n_rows, link_code, capture, n_stages, out_preds, start)
    # lane/cpu3-gbdt-b: the reshape and the link on the device, written
    # straight into the caller's buffer (`predict_multi_linked_into`); the
    # host copy loops and the host softmax / sigmoid are gone
    if mode == PREDICT_RAW:
        return predict_multi_linked_into(ctx, tm, xs, n_rows, LINK_RAW, out_preds, start)
    if dim < 2:
        raise Error(
            "gbdt_predict_multi: a probability mode needs a"
            " multi-dimensional model; this one has dim " + String(dim)
            + ". A two-class problem's link is the sigmoid, which"
            " Logloss's own predict_proba applies."
        )
    if mode == PREDICT_SOFTMAX:
        return predict_multi_linked_into(
            ctx, tm, xs, n_rows, LINK_SOFTMAX, out_preds, start
        )
    if mode == PREDICT_SIGMOID:
        return predict_multi_linked_into(
            ctx, tm, xs, n_rows, LINK_SIGMOID, out_preds, start
        )
    raise Error(
        "gbdt_predict_multi: unknown mode " + String(mode)
    )


def gbdt_predict(
    ctx: DeviceContext,
    text: String,
    x: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    out_preds: MutPointer[Float32, MutUntrackedOrigin],
) raises -> Int:
    """Apply a `model_text` model to RAW column-major floats.

    Returns the number of rows written, which is `n_rows`; the return is
    there so a caller can assert the boundary agreed about the shape rather
    than trusting it.

    RAW APPROXES, per policy choice 3 above.
    """
    if n_rows <= 0:
        raise Error("gbdt_predict: n_rows must be positive")
    var tm = load_model_text(text)
    var n_features = model_input_features(tm)

    # resize + memcpy, the same swap gbdt_fit made
    var n_x = n_rows * n_features
    var xs = List[Float32]()
    xs.resize(n_x, Float32(0.0))
    unsafe_memcpy(dest=xs.unsafe_ptr(), src=x, count=n_x)

    var p = predict_floats(ctx, tm, xs, n_rows)
    for i in range(n_rows):
        out_preds.unsafe_store(i, p[i])
    return n_rows
