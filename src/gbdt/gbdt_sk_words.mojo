# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS THE FOUR SCIKIT-LEARN BOOSTING CLASSES APPEND TO THEIR NEW WORDS (GradientBoostingClassifier / Regressor,
HistGradientBoostingClassifier / Regressor), in one place: their count and their indices. The packer
(gbdt/gbdt_schema.mojo `_sk_words`) appends them in this order before the feature-list tail; the member
(gbdt/gbdt_member.mojo) reads them at NEW into its slot's `sk` and indexes that list by these names.

TO ADD A WORD: a new index before GBDT_SK_W_INIT (which stays the last and moves up), `GBDT_SK_WORDS` one higher, one
`words.append` in that place of `_sk_words`, one range test in the member's `_mint`. Nothing else holds the count.
Constants only, no imports."""

#: how many there are
comptime GBDT_SK_WORDS = 29
#: max_features' form (GBDT_SK_MF_*) and its number
comptime GBDT_SK_W_MF_FORM = 0
comptime GBDT_SK_W_MF_VALUE = 1
#: n_iter_no_change (0: no early stopping)
comptime GBDT_SK_W_ITER = 2
#: validation_fraction: a fraction in (0, 1); -k: k rows; 0: None, the training rows
comptime GBDT_SK_W_VFRAC = 3
#: early stopping: 0 off, 1 on, 2 'auto' (on above 10000 rows)
comptime GBDT_SK_W_EARLY = 4
#: the family: GBDT_SK_GB or GBDT_SK_HGB
comptime GBDT_SK_W_FAMILY = 5
#: min_samples_leaf, min_weight_fraction_leaf, min_impurity_decrease, ccp_alpha, warm_start (0 or 1)
comptime GBDT_SK_W_LEAF = 6
comptime GBDT_SK_W_WFRAC = 7
comptime GBDT_SK_W_MIN_DECREASE = 8
comptime GBDT_SK_W_CCP = 9
comptime GBDT_SK_W_WARM = 10
#: the Huber level: GradientBoostingRegressor(loss='huber')'s `alpha`; 0 for any other loss
comptime GBDT_SK_W_HUBER = 11
#: min_samples_split and min_samples_leaf as fractions of the fit's rows; 0: given as counts
comptime GBDT_SK_W_SPLIT_FRACTION = 12
comptime GBDT_SK_W_LEAF_FRACTION = 13
#: HistGradientBoosting's interaction_cst as a word: 0 none or the groups themselves, GBDT_SK_INTER_*
comptime GBDT_SK_W_INTERACTION = 14
#: HistGradientBoostingClassifier's class_weight: 0 None, 1 'balanced'
comptime GBDT_SK_W_CLASS_WEIGHT = 15
#: HistGradientBoosting's `scoring`: 0 'loss', else the scorer's code + 1 (core/msel_scorer_words.mojo
#: `msel_scorer_code`; None is the class's own score: accuracy, or R^2)
comptime GBDT_SK_W_SCORING = 16
#: (lane w1070) HistGradientBoosting's categorical_features: the form of the value (GBDT_SK_CAT_*), whose items are the
#: C words of the feature-list tail: the column indices, the mask's 0 / 1 words (one a feature), or one placeholder a
#: column name (the fit reads the names' columns from its option words, core/member_fit_names.mojo)
comptime GBDT_SK_W_CATEGORICAL = 17
#: (lane w1089b) the options of a `scoring` given as a make_scorer, GBDT_SK_SCORER_WORDS of them from this index: the
#: sign flipped (0 or 1), top_k's k (0: the row's), the F score's beta (-1), zero_division (-1), multioutput (0),
#: force_finite (-1), whether an alpha / power is given and its value, the normalize / adjusted / average flag (-1) and
#: kappa's weights (0). A scorer's name, None and 'loss' hold those in the brackets. Written by gbdt/gbdt_schema.mojo
#: `_sk_words`, read by gbdt/stage_scorer.mojo `stage_scorer_options`
comptime GBDT_SK_W_SCORER_OPTS = 18
comptime GBDT_SK_SCORER_WORDS = 10
#: the GradientBoosting pair's `init`=<an estimator>: the bits of that state's handle, 0 for None, 'zero' and the other
#: family. ALWAYS THE LAST of these words: core/member_handle_words.mojo finds it there. (28 since the scorer's options
#: before it, lane w1089b)
comptime GBDT_SK_W_INIT = 28

#: the forms of categorical_features: None; column indices; a boolean mask with a flag set; column names; 'from_dtype'
#: (the columns a table X gives as categoricals: the fit reads them, an array X has none); a boolean mask without a
#: set flag (its one item is its length, which the fit holds against X's width; the fit is the one without the
#: parameter). The last two are audit w1070a's.
comptime GBDT_SK_CAT_NONE = 0
comptime GBDT_SK_CAT_INDICES = 1
comptime GBDT_SK_CAT_MASK = 2
comptime GBDT_SK_CAT_NAMES = 3
comptime GBDT_SK_CAT_DTYPE = 4
comptime GBDT_SK_CAT_MASK_NONE = 5

comptime GBDT_SK_INTER_PAIRWISE = 1
comptime GBDT_SK_INTER_SINGLE = 2
#: the families
comptime GBDT_SK_GB = 1
comptime GBDT_SK_HGB = 2
#: the max_features forms: None (every feature), an int count, a float fraction, 'sqrt', 'log2'
comptime GBDT_SK_MF_ALL = 0
comptime GBDT_SK_MF_COUNT = 1
comptime GBDT_SK_MF_FRACTION = 2
comptime GBDT_SK_MF_SQRT = 3
comptime GBDT_SK_MF_LOG2 = 4
