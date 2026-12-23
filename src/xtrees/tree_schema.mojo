# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DECISION TREE SCHEMA'S FINISH (lane M-TREES, pass 3, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C18):
DecisionTreeClassifier / DecisionTreeRegressor with `splitter='random'` on the C path, and (lane w732)
ExtraTreeClassifier / ExtraTreeRegressor, the same rows with scikit-learn's defaults for them (splitter='random',
max_features 'sqrt' / 1.0) and the same kinds 0 / 1. Python-free.

THE PYTHON DOOR (bindings/member_tree_boundary_door.mojo `tree_public_fit` :314-331 and
bindings/trees_public_forest_door.mojo `forest_dt_random_inner` :1087): a random-splitter tree checks its own
settings (`forest_refresh`: the RF-layout tree's checks, `_rf_arguments` :410) and then fits ONE extremely randomized
tree: an unfitted ExtraTrees estimator of its kind with the ExtraTrees defaults and n_estimators=1, bootstrap=False,
max_features = 1.0 when the tree's is None (else the tree's), max_depth, min_samples_split, min_samples_leaf,
max_leaf_nodes, min_impurity_decrease, criterion, min_weight_fraction_leaf, random_state (0 for None), numeric_mode
and (a classifier) class_weight copied from the tree. That inner estimator fits on the ExtraTrees member and the tree
predicts through it.

THE C FORM: core/schema/tree.json packs the tree's RF-layout words (core/forest_member_run.mojo module note) and
marks the random splitter in word 1 (TREE_LAYOUT_RANDOM, the splitter's spelling code 2; 0 is 'best'); two settings
the RF layout does not keep is written for the random splitter only: `max_depth=None` as the "no reading" word of
RF slot 4 (a when gate, word 27; the RF layout keeps None as 2**31 - 1). `max_leaf_nodes` is RF slot 17 with either
splitter (-1 for None; the best splitter's RF builder grows best-first from it). This finish turns those words into the
ExtraTrees layout of the inner estimator, the 22 slots of bindings/trees_public_forest_door.mojo `_et_config` :849
in their order and conversions, so the Tree member (family 13) fits and predicts a random-splitter tree on the
ExtraTrees image its route row names second (core/member_route_rows_fam2c.mojo; core/forest_member_run.mojo
`_route_entry`), with the bits of the Python door's inner ExtraTrees fit on the same column:

  ET slot  value                                       from
  0 1 2    0 (rows, columns, classes: the fit's)        fixed
  3        n_estimators 1                               fixed
  4        max_depth, -1 for None                       RF slot 4 (its int), the gate's word 27
  5        min_samples_split                            RF slot 9
  6        min_samples_leaf                             RF slot 8
  7        min_weight_fraction_leaf (float)             RF slot 16 when packed (nonzero), else 0.0
  8 9      max_features (spec, fraction)                RF words 3-5 (form, count, fraction): None -> the inner
                                                        1.0; extra_trees.json `et_max_features_hook`'s rule
                                                        (core/extra_trees_schema.mojo): 'sqrt' -1, 'log2' -2, a
                                                        count (count, 0.0), a fraction f (0, f), and on a
                                                        regressor a float 1.0 is None (-3, 0.0); a bool (count
                                                        word 1 beside the fraction form) is float() of it and
                                                        stays (0, 1.0) / (0, 0.0). For splitter='random' the
                                                        reader packs the value unchecked (tree.json range_when:
                                                        the RF checks are the best splitter's); the ExtraTrees
                                                        image refuses a bad count or fraction in its words
  10       min_impurity_decrease (float)                RF slot 10
  11 12    bootstrap 0, oob_score 0                     fixed
  13       random_state                                 RF slot 13 (None packed 0)
  14 15    warm_start 0, ccp_alpha 0.0                  fixed (ccp_alpha travels as the fit's option word 0 and the
                                                        member prunes after the export, lane w643b)
  16       has_class_weight 0                           a class weight travels as the fit's row weights (the
                                                        schema's fit option word 1, core/forest_class_weight.mojo),
                                                        which clears this slot in the door's request anyway
  17 18    monotonic_cst 0, max_samples 0               fixed (a monotonic_cst travels as the fit's option words 8..
                                                        and the member refuses it on this layout, lane w652)
  19       max_leaf_nodes, -1 for None                  RF slot 17 (-1 in words of fewer slots)
  20       device 1                                     fixed (extra_trees.json fixed_slots)
  21       criterion code                               RF word 2 (the same codes in both layouts)
The head: word 1 = 1 (the ET layout), word 2 = -1 (no RF criterion word), words 3-5 the ET defaults (0, 0, 1.0),
6 and 7 = 0, 8 the mode word (written after the finish), 9 = the tree's inference_engine word (the same codes in both
layouts), 10 and 11 = 0, 12 = 22.

Refusals the inner estimator adds are the schema's (tree.json: criterion='mse' on a random regressor, in the
ExtraTrees words); nothing here refuses. A best-splitter tree's words pass through unchanged (one compare).
Cost: once per construction (about 80 words), never per fit, tree or row. Serial by nature.
"""
from std.memory import bitcast
from core.member_schema_text import schema_word_put

#: word 1 of a tree's packed words: 0 'best' (the RF layout), TREE_LAYOUT_RANDOM 'random' (turned into the ET
#: layout here; core/schema/tree.json splitter spellings)
comptime TREE_LAYOUT_RANDOM = 2
comptime _HEAD = 13
comptime _RF_SLOTS_WORD = 12
comptime _ET_SLOTS = 22
#: the RF slots read (core/forest_config_run.mojo; bindings/trees_public_forest_door.mojo `_rf_config` :791)
comptime _RF_MAX_DEPTH = 4
comptime _RF_MAX_LEAF_NODES = 17
comptime _RF_MIN_SAMPLES_LEAF = 8
comptime _RF_MIN_SAMPLES_SPLIT = 9
comptime _RF_MIN_IMPURITY = 10
comptime _RF_RANDOM_STATE = 13
comptime _RF_MIN_WEIGHT_FRACTION = 16
#: core/forest_config_run.mojo FOREST_FEATURES_*
comptime _FORM_ALL = 0
comptime _FORM_SQRT = 1
comptime _FORM_LOG2 = 2
comptime _FORM_COUNT = 3
#: extratrees/estimator.mojo MAX_FEATURES_SQRT / _LOG2 / _ALL (core/extra_trees_schema.mojo)
comptime _ET_MF_SQRT = -1
comptime _ET_MF_LOG2 = -2
comptime _ET_MF_ALL = -3
#: tree.json kind 1: DecisionTreeRegressor and ExtraTreeRegressor
comptime _REGRESSOR_KIND = 1


@always_inline
def _rf_int(words: List[Float64], slot: Int) -> Int:
    """The int reading of RF slot `slot` (its word's Int64 bits)."""
    return Int(bitcast[DType.int64](words[_HEAD + 3 * slot]))


@always_inline
def _rf_float(words: List[Float64], slot: Int) -> Float64:
    return words[_HEAD + 3 * slot + 1]


@always_inline
def _rf_unread(words: List[Float64], slot: Int) -> Bool:
    return words[_HEAD + 3 * slot + 2] != 0.0


def _int_slot(mut words: List[Float64], slot: Int, value: Int):
    """An ET slot the door writes with `_word` / `_slot_int`: (value's bits, float(value), 0)."""
    var at = _HEAD + 3 * slot
    schema_word_put(words, at, bitcast[DType.float64](Int64(value)))
    schema_word_put(words, at + 1, Float64(value))
    schema_word_put(words, at + 2, 0.0)


def _float_slot(mut words: List[Float64], slot: Int, value: Float64):
    """An ET slot the door writes with `_slot_float` (`gbdt_fit_param_py` of a float: Python's int() and the
    float): (int(value)'s bits, value, 0)."""
    var whole = Int64(0)
    if value == value and value > -9.2e18 and value < 9.2e18:
        whole = Int64(Int(value))
    var at = _HEAD + 3 * slot
    schema_word_put(words, at, bitcast[DType.float64](whole))
    schema_word_put(words, at + 1, value)
    schema_word_put(words, at + 2, 0.0)


def tree_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """THE SCHEMA'S FINISH OF A DECISION TREE (spec C18; the table's `schema_finish` dispatch calls it after the
    parameter loop): a random-splitter tree's RF-layout words become its inner ExtraTrees estimator's NEW words
    (module note); a best-splitter tree's are left as they are."""
    if len(words) < _HEAD or Int(words[1]) != TREE_LAYOUT_RANDOM:
        return
    var slots = Int(words[_RF_SLOTS_WORD])
    if slots < 16 or len(words) != _HEAD + 3 * slots:
        raise Error("RuntimeError: mojolearn core: a DecisionTree schema packs the 13 head words and 16 to 18 RF "
            + "slots, got " + String(len(words)) + " words")
    # max_features: the inner estimator's value (the tree's, or 1.0 for None), then the ET slot rule
    var form = Int(words[3])
    var spec = 0
    var fraction = 0.0
    if form == _FORM_ALL:
        if kind == _REGRESSOR_KIND:
            spec = _ET_MF_ALL  # the inner 1.0 is a float 1.0: None on a regressor (`_et_derive`)
        else:
            fraction = 1.0
    elif form == _FORM_SQRT:
        spec = _ET_MF_SQRT
    elif form == _FORM_LOG2:
        spec = _ET_MF_LOG2
    elif form == _FORM_COUNT:
        spec = Int(words[4])
    else:
        fraction = words[5]
        # count word 1 beside the fraction form: a BOOL max_features (the reader's random-splitter packing,
        # tree.json's note): `_et_derive` :505 keeps an int-typed 1.0 (True), so only a float 1.0 becomes None
        if kind == _REGRESSOR_KIND and fraction == 1.0 and words[4] == 0.0:
            spec = _ET_MF_ALL
            fraction = 0.0
    var max_depth = -1 if _rf_unread(words, _RF_MAX_DEPTH) else _rf_int(words, _RF_MAX_DEPTH)
    var weight_fraction = _rf_float(words, _RF_MIN_WEIGHT_FRACTION) if slots > 16 else 0.0
    var mode = words[8]
    var criterion = Int(words[2])
    var made = List[Float64](length=_HEAD + 3 * _ET_SLOTS, fill=0.0)
    made[0] = Float64(kind)
    made[1] = 1.0
    made[2] = -1.0
    made[3] = 0.0
    made[4] = 0.0
    made[5] = 1.0
    made[8] = mode
    # (lane w732) the tree's own inference_engine word: both layouts hold it in word 9 with the same codes ('auto' is
    # sequential, 0, on an identical library and parallel_groves, 1, on a fast one: the schema's fast_spellings). It
    # was always the 'auto' word, so an engine asked for with splitter='random' was accepted and not read
    made[9] = words[9]
    made[_RF_SLOTS_WORD] = Float64(_ET_SLOTS)
    _int_slot(made, 0, 0)
    _int_slot(made, 1, 0)
    _int_slot(made, 2, 0)
    _int_slot(made, 3, 1)
    _int_slot(made, 4, max_depth)
    _int_slot(made, 5, _rf_int(words, _RF_MIN_SAMPLES_SPLIT))
    _int_slot(made, 6, _rf_int(words, _RF_MIN_SAMPLES_LEAF))
    _float_slot(made, 7, weight_fraction)
    _int_slot(made, 8, spec)
    _float_slot(made, 9, fraction)
    _float_slot(made, 10, _rf_float(words, _RF_MIN_IMPURITY))
    _int_slot(made, 11, 0)
    _int_slot(made, 12, 0)
    _int_slot(made, 13, _rf_int(words, _RF_RANDOM_STATE))
    _int_slot(made, 14, 0)
    _float_slot(made, 15, 0.0)
    _int_slot(made, 16, 0)
    _int_slot(made, 17, 0)
    _int_slot(made, 18, 0)
    _int_slot(made, 19, _rf_int(words, _RF_MAX_LEAF_NODES) if slots > _RF_MAX_LEAF_NODES else -1)
    _int_slot(made, 20, 1)
    _int_slot(made, 21, criterion)
    words = made^
