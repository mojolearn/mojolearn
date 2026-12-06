# SPDX-License-Identifier: Apache-2.0
"""THE DART NEW WORDS FROM ITS SETTINGS, WITH NO PYTHON (lane fam1-c, 2026-12-06): the MEMBER_OP_NEW words of
gbdt/dart_member.mojo (DARTClassifier kind 0, DARTRegressor kind 1) built from the estimator's settings as plain
values, for a caller with no Python (the C library, the Mojo API): the one packing of core/schema/dart.json (its
"packer"). The words are not one parameter per word (skip_drop's 53-bit threshold, the bagging switch, the node cap,
the members' typed configuration), so the schema's word-per-parameter packing cannot write them.

What it does is bindings/trees_public_dart_door.mojo `dart_words` (the settings' reads) followed by
bindings/member_dart_boundary_door.mojo `_dart_params` (the word layout), over the SAME core bodies those call:
`_dart_thr` and `_sub_seed` (xtrees/trees_boost_run.mojo), `dart_member_config` (core/trees_dart_rounds_run.mojo).
The settings arrive validated (core/schema/dart.json, at their stages: the constructor's ranges and seed rule; the
fit's int() / float() readings and the first member's leaf cap), so nothing here refuses. One body, later: the
Python door's `_dart_params` is the Python pass's to switch to this function (a bindings/ edit, not this lane's).

`col_seed_refused`: the door records an invalid `feature_fraction_seed` as word 18 (refused only by a fit that
samples columns); the staged path refuses an invalid seed at construction (the constructor's seed rule), so it
passes False there. Cost: once per member construction (about 75 words), never per fit, row or predict.
"""
from std.memory import bitcast
from core.trees_dart_rounds_run import DartMemberShape, dart_member_config
from xtrees.trees_boost_run import _dart_thr, _sub_seed

#: gbdt/dart_member.mojo `_HEAD`: the words ahead of the members' parameter slots
comptime DART_NEW_HEAD = 27


def _int_word(value: Int) -> Float64:
    """An int word: the Float64 bit pattern of its Int64 (seeds and thresholds travel exactly)."""
    return bitcast[DType.float64](Int64(value))


def dart_new_words(kind: Int, n_estimators: Int, learning_rate: Float64, num_leaves: Int, max_depth: Int,
                   min_child_samples: Int, reg_lambda: Float64, max_bin: Int, drop_rate: Float64, max_drop: Int,
                   skip_drop: Float64, xgboost_dart_mode: Bool, uniform_drop: Bool, drop_seed: Int,
                   random_state: Int, reg_alpha: Float64, max_delta_step: Float64, colsample_bytree: Float64,
                   subsample: Float64, subsample_freq: Int, feature_fraction_seed: Int, bagging_seed: Int,
                   col_seed_refused: Bool = False) -> List[Float64]:
    """The NEW words of a DART member (gbdt/dart_member.mojo module note). `kind` 0 classifier, 1 regressor;
    `max_depth` -1 for None (the door's `dart_member_shape`); the seeds as validated ints (None read as 0)."""
    # `dart_words`: the bag (subsample_freq > 0 and subsample < 1) and its seed; the column seed only where the
    # fit samples columns
    var bag = subsample_freq > 0 and subsample < 1.0
    var bag_seed = bagging_seed if bag else 0
    var col_seed = feature_fraction_seed if colsample_bytree < 1.0 and not col_seed_refused else 0
    var words = List[Float64](capacity=DART_NEW_HEAD + 60)
    words.append(0.0 if kind == 0 else 1.0)
    words.append(Float64(n_estimators))
    words.append(Float64(2 * num_leaves - 1))
    words.append(_int_word(_dart_thr(skip_drop)))
    words.append(1.0 if uniform_drop else 0.0)
    words.append(1.0 if xgboost_dart_mode else 0.0)
    words.append(Float64(max_drop))
    words.append(drop_rate)
    words.append(learning_rate)
    words.append(reg_lambda)
    words.append(reg_alpha)
    words.append(max_delta_step)
    words.append(1.0 if bag else 0.0)
    words.append(Float64(subsample_freq))
    words.append(subsample)
    words.append(_int_word(bag_seed))
    words.append(colsample_bytree)
    words.append(_int_word(col_seed))
    words.append(1.0 if col_seed_refused and colsample_bytree < 1.0 else 0.0)
    words.append(_int_word(random_state))
    words.append(_int_word(drop_seed))
    if n_estimators > 0:
        # the members' typed configuration (`_dart_params` with a first member), as the door's fit takes it
        var config = dart_member_config(DartMemberShape(max_depth=max_depth, num_leaves=num_leaves,
                                                        min_child_samples=min_child_samples, max_bin=max_bin),
                                        random_state)
        words.append(Float64(config.criterion))
        words.append(Float64(config.features.form))
        words.append(Float64(config.features.count))
        words.append(config.features.fraction)
        words.append(1.0 if config.bins_image else 0.0)
        var slots = len(config.ints)
        words.append(Float64(slots))
        for k in range(slots):  # small-loop(the member configuration's sixteen parameter slots, once per construction)
            words.append(_int_word(config.ints[k]))
            words.append(config.floats[k])
            words.append(1.0 if config.bad[k] != 0 else 0.0)
    else:
        for _ in range(6):  # small-loop(the five member configuration words and the zero slot count)
            words.append(0.0)
    return words^
