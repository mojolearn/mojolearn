# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GBDT CLASSES' KINDS AND THE OTHER LIBRARIES' PARAMETER NAMES, MODEL-FREE (lane split-seams-a, round 3,
2026-12-08): moved unchanged from core/gbdt_schema.mojo (which imports them back): the member kinds, S4's alias table
and `gbdt_schema_names` (CatBoost / XGBoost / LightGBM spellings onto the class's parameters, once per construction or
set_params, core/member_host_door.mojo), with `_same`, the one value comparison it uses. A split build's front compiles
this file and none of the GBDT fit code core/gbdt_schema.mojo imports. Imports no member and no kernel."""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE,
)
from core.member_schema_text import schema_param_index

# ---- the member kinds (gbdt/gbdt_member.mojo `_KIND_*`; core/schema/gbdt.json "kind")
comptime GBDT_KIND_CLASSIFIER = 0
comptime GBDT_KIND_BOOSTER = 1
comptime GBDT_KIND_REGRESSOR = 2
comptime GBDT_KIND_FEATURE_FREQ = 3
comptime GBDT_KIND_ORDERED = 4
#: HistGradientBoostingClassifier / HistGradientBoostingRegressor (lane w520-s4a): their own NEW kind words, so a saved
#: or nested state names its class; the member serves them as kinds 0 and 2 (gbdt/gbdt_member.mojo `_kind_word`), the
#: scikit-learn words telling the two pairs apart (gbdt/gbdt_schema.mojo `_sk_words`)
comptime GBDT_KIND_HIST_CLASSIFIER = 7
comptime GBDT_KIND_HIST_REGRESSOR = 8

#: NEW's kind word of GradientBoosting.from_text: the booster with its saved model in its words (gbdt/gbdt_member.mojo `_KIND_TEXT_MODEL`; kind 5, HostGBDT, deleted 2026-12-17)
comptime GBDT_KIND_TEXT_MODEL = 6


def _same(a: SchemaValue, b: SchemaValue) -> Bool:
    """bindings/parameter_names_unpack.mojo `same_parameter_value`: None is None; one type and equal for int,
    float, str and bool; anything else differs."""
    if a.kind != b.kind:
        return False
    if a.kind == SCHEMA_VALUE_NONE:
        return True
    if a.kind == SCHEMA_VALUE_INT:
        return a.integer == b.integer
    if a.kind == SCHEMA_VALUE_FLOAT or a.kind == SCHEMA_VALUE_BOOL:
        return a.number == b.number
    if a.kind == SCHEMA_VALUE_TEXT:
        return a.text == b.text
    return False


# ---------------------------------------------------------------- S4: the other libraries' parameter names


struct GbdtNames(Movable):
    """`gbdt_schema_names`' answer: `changed` False keeps the caller's keys and values (the common call: no copy)."""
    var changed: Bool
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self):
        self.changed = False
        self.keys = List[String]()
        self.values = List[SchemaValue]()


def _row(mut table: List[String], name: String, canonical: String, libraries: String, note: String):
    table.append(name.copy())
    table.append(canonical.copy())
    table.append(libraries.copy())
    table.append(note.copy())


def _alias_row(name: String, mut canonical: String, mut libraries: String, mut note: String) -> Bool:
    """One row of bindings/mojolearn/_boosting_param_names.py BOOSTING_PARAMETER_NAMES: its canonical name and,
    for a name whose meaning differs (`same` False), its libraries and note ("" for a same-meaning name)."""
    var same: List[String] = ["iterations", "n_estimators", "num_boost_round", "n_estimators", "num_trees",
        "n_estimators", "num_tree", "n_estimators", "num_iterations", "n_estimators", "num_iteration", "n_estimators",
        "n_iter", "n_estimators", "num_round", "n_estimators", "num_rounds", "n_estimators", "nrounds", "n_estimators",
        "max_iter", "n_estimators", "eta", "learning_rate", "shrinkage_rate", "learning_rate", "depth", "max_depth",
        "num_leaves", "max_leaves", "max_leaf", "max_leaves", "max_leaf_nodes", "max_leaves", "reg_lambda",
        "l2_leaf_reg", "lambda", "l2_leaf_reg", "lambda_l2", "l2_leaf_reg", "l2_regularization", "l2_leaf_reg",
        "random_seed", "random_state", "seed", "random_state", "bagging_fraction", "subsample", "sub_row", "subsample",
        "colsample_bytree", "feature_fraction", "sub_feature", "feature_fraction", "min_child_weight",
        "min_child_hessian", "min_sum_hessian_in_leaf", "min_child_hessian", "min_sum_hessian_per_leaf",
        "min_child_hessian", "min_sum_hessian", "min_child_hessian", "min_hessian", "min_child_hessian", "lambda_l1",
        "reg_alpha", "l1_regularization", "reg_alpha", "max_tree_output", "max_delta_step", "max_leaf_output",
        "max_delta_step", "mc", "monotone_constraints", "monotone_constraint", "monotone_constraints",
        "monotonic_cst", "monotone_constraints", "monotone_constraining_method", "monotone_constraints_method",
        "mc_method", "monotone_constraints_method", "monotone_splits_penalty", "monotone_penalty", "ms_penalty",
        "monotone_penalty", "mc_penalty", "monotone_penalty", "bin_construct_sample_cnt", "border_build_max_samples",
        "subsample_for_bin", "border_build_max_samples", "od_pval", "od_pvalue", "loss_function", "loss", "objective",
        "loss", "categorical_feature", "cat_features", "categorical_features", "cat_features", "cat_feature",
        "cat_features", "categorical_column", "cat_features", "cat_column", "cat_features", "device_type", "device"]
    for k in range(0, len(same), 2):  # small-loop(the table's same-meaning rows), only for a key no param holds
        if same[k] == name:
            canonical = same[k + 1].copy()
            note = String("")
            return True
    # (name, canonical, libraries, note) of the rows whose meaning differs
    # (the notes as runtime Strings: their shared tails are joined once per lookup of an unknown key, never per
    # call that uses the canonical names)
    var keep = String("use min_data_in_leaf, CatBoost's meaning: a leaf with fewer than that many rows is not split")
    var gain = String("is a loss reduction; use min_split_gain, whose units follow score_function")
    var once = String("use feature_fraction, which samples features once per tree")
    var od = String("early stopping here is the overfitting detector: use od_type='Iter' and od_wait=<rounds>, with eval_set in fit")
    var pos = String("computes the weight from the labels; use scale_pos_weight=<negative rows / positive rows>")
    var boost = String("picks gbdt, dart, goss or rf; boosting_type here is CatBoost's 'Plain' or 'Ordered' (LightGBM's gbdt is 'Plain')")
    var hot = String("is a cardinality threshold; use one_hot_features, the column indices to one-hot encode")
    var other = List[String]()
    _row(other, "max_bin", "border_count", "CatBoost, XGBoost, LightGBM",
         "max_bin counts bins in XGBoost and LightGBM but split borders in CatBoost; use border_count, the number of split borders per numeric feature")
    _row(other, "min_child_samples", "min_data_in_leaf", "CatBoost, LightGBM",
         String("min_child_samples bounds each child's rows in LightGBM; ") + keep)
    _row(other, "min_data_per_leaf", "min_data_in_leaf", "LightGBM",
         String("LightGBM's min_data_per_leaf bounds each child's rows; ") + keep)
    _row(other, "min_data", "min_data_in_leaf", "LightGBM", String("LightGBM's min_data bounds each child's rows; ") + keep)
    _row(other, "min_samples_leaf", "min_data_in_leaf", "LightGBM",
         String("LightGBM's min_samples_leaf bounds each child's rows; ") + keep)
    _row(other, "gamma", "min_split_gain", "XGBoost", String("XGBoost's gamma ") + gain)
    _row(other, "min_split_loss", "min_split_gain", "XGBoost", String("XGBoost's min_split_loss ") + gain)
    _row(other, "min_gain_to_split", "min_split_gain", "LightGBM", String("LightGBM's min_gain_to_split ") + gain)
    _row(other, "min_gain_split", "min_split_gain", "LightGBM", String("LightGBM's min_gain_split ") + gain)
    _row(other, "rsm", "feature_fraction", "CatBoost", String("CatBoost's rsm samples features at each split; ") + once)
    _row(other, "colsample_bylevel", "feature_fraction", "CatBoost, XGBoost",
         String("colsample_bylevel samples features per level; ") + once)
    _row(other, "colsample_bynode", "feature_fraction", "XGBoost",
         String("colsample_bynode samples features per node; ") + once)
    _row(other, "feature_fraction_bynode", "feature_fraction", "LightGBM",
         String("feature_fraction_bynode samples features per node; ") + once)
    _row(other, "early_stopping_rounds", "od_wait", "CatBoost, XGBoost, LightGBM", od)
    _row(other, "early_stopping_round", "od_wait", "LightGBM", od)
    _row(other, "early_stopping", "od_wait", "LightGBM", od)
    _row(other, "n_iter_no_change", "od_wait", "LightGBM", od)
    _row(other, "one_hot_max_size", "one_hot_features", "CatBoost", String("one_hot_max_size ") + hot)
    _row(other, "max_cat_to_onehot", "one_hot_features", "XGBoost, LightGBM", String("max_cat_to_onehot ") + hot)
    _row(other, "class_weight", "class_weights", "LightGBM",
         "LightGBM's class_weight takes a dict or 'balanced'; use class_weights, one weight per class in label order")
    _row(other, "auto_class_weights", "class_weights", "CatBoost",
         "auto_class_weights computes weights; use class_weights, one weight per class in label order")
    _row(other, "is_unbalance", "scale_pos_weight", "LightGBM", String("LightGBM's is_unbalance ") + pos)
    _row(other, "unbalance", "scale_pos_weight", "LightGBM", String("LightGBM's unbalance ") + pos)
    _row(other, "unbalanced_sets", "scale_pos_weight", "LightGBM", String("LightGBM's unbalanced_sets ") + pos)
    _row(other, "alpha", "reg_alpha", "XGBoost, LightGBM",
         "alpha is the L1 penalty in XGBoost but the Huber and quantile level in LightGBM; use reg_alpha for the L1 penalty, or loss_alpha / loss_delta for the loss")
    _row(other, "boosting", "boosting_type", "LightGBM", String("LightGBM's boosting ") + boost)
    _row(other, "boost", "boosting_type", "LightGBM", String("LightGBM's boost ") + boost)
    _row(other, "task_type", "device", "CatBoost",
         "CatBoost's task_type takes 'CPU' or 'GPU'; use device='cpu' or device='gpu'")
    for k in range(0, len(other), 4):  # small-loop(the table's different-meaning rows)
        if other[k] == name:
            canonical = other[k + 1].copy()
            libraries = other[k + 2].copy()
            note = other[k + 3].copy()
            return True
    return False


def gbdt_schema_names(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) raises -> GbdtNames:
    """S4: another library's spelling of a parameter of GradientBoosting onto the parameter (module note). A name the
    class holds is never looked up (the common call: one index scan per key, nothing copied); a name the table lacks
    is left for the reader, which refuses it in Python's words. Once per construction or set_params.
    GradientBoostingClassifier / GradientBoostingRegressor take scikit-learn's parameters, which have no other
    spellings (lane w520-s4: the CatBoost / XGBoost / LightGBM names reached them through this table before; their
    schema entries no longer name it), so only the booster's names are mapped."""
    var out = GbdtNames()
    if e.kind != GBDT_KIND_BOOSTER:
        return out^
    var extra = False
    for k in range(len(keys)):  # small-loop(the caller's named parameters)
        if schema_param_index(e, keys[k]) < 0:
            extra = True
    if not extra:
        return out^
    out.changed = True
    var given_as = List[String]()  # per output key: the spelling it came as
    for k in range(len(keys)):  # small-loop(canonical and unknown names first, unchanged)
        var canonical = String("")
        var libraries = String("")
        var note = String("")
        if (schema_param_index(e, keys[k]) >= 0 or not _alias_row(keys[k], canonical, libraries, note)
                or schema_param_index(e, canonical) < 0):
            out.keys.append(keys[k].copy())
            out.values.append(values[k].copy())
            given_as.append(keys[k].copy())
    for k in range(len(keys)):  # small-loop(then the other libraries' names, onto their canonical names)
        var canonical = String("")
        var libraries = String("")
        var note = String("")
        if (schema_param_index(e, keys[k]) >= 0 or not _alias_row(keys[k], canonical, libraries, note)
                or schema_param_index(e, canonical) < 0):
            continue
        if note.byte_length() > 0:
            raise Error("ValueError: " + keys[k] + " (" + libraries + ") is not accepted: " + note)
        var at = -1
        for i in range(len(out.keys)):  # small-loop(the keys kept so far)
            if out.keys[i] == canonical:
                at = i
        if at >= 0:
            var first = given_as[at].copy()
            var yields = False
            if first == canonical and e.kind == GBDT_KIND_BOOSTER:
                # GradientBoosting's positional rule: a canonical value equal to its default yields to the other
                # spelling (bindings/trees_gbdt_parameter_names_unpack.mojo:51-56)
                var j = schema_param_index(e, canonical)
                yields = _same(out.values[at], e.params[j].default_value)
            if _same(out.values[at], values[k]):
                continue
            if not yields:
                raise Error("ValueError: " + canonical + " was given twice with different values, as " + first
                    + " and " + keys[k] + "; give one of them")
            out.values[at] = values[k].copy()
            given_as[at] = keys[k].copy()
            continue
        out.keys.append(canonical.copy())
        out.values.append(values[k].copy())
        given_as.append(keys[k].copy())
    return out^
