# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BIRCH'S PARAMETER HOOK (lane w735, 2026-12-23; docs/plans/SCHEMA_READER_SPEC.md C16): `n_clusters`, which is None, an
int or a clusterer (scikit-learn 1.9.1 sklearn/cluster/_birch.py `_global_clustering`), into the Birch member's NEW words
(hierarchy/hierarchy_member.mojo module note): [20] the grouping, and the seventeen words of the AgglomerativeClustering
that groups the subclusters:

  None                       grouping 0: nothing else.
  an int                     grouping 1: AgglomerativeClustering(n_clusters): ward linkage, euclidean, every other setting
                             its default.
  an AgglomerativeClustering grouping 2: that estimator's own NEW words, its connectivity matrix's values after Birch's
                             (its settings as they are when Birch is made: the core copies a nested estimator).
  another clusterer          grouping 3 (audit w735a): [21] its family, [22] its kind, [23] how many NEW words it has, and
                             those words after Birch's: KMeans and its variants, DBSCAN, HDBSCAN, OPTICS, MeanShift,
                             AffinityPropagation, SpectralClustering, the mixtures, the maps, PhenoGraph, Birch itself:
                             every class whose fit_predict labels the rows of an X.

Refused: an estimator that is no clusterer, and the clusterers with no fit_predict of rows (FeatureAgglomeration, whose
fit_predict scikit-learn removes too; Leiden and Louvain, which read a graph). A clusterer's own values are checked at
Birch's fit, in its words (core/member_host_params.mojo `member_host_spec_nested_fit`).

Called by the generated hook dispatch with `(e, at, finals, mut words, validate)` (`validate` False: pack only, never
raise). Once per construction and per fit stage check. Serial by nature.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_ESTIMATOR_CLUSTERER,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_text_format
from core.member_families import MEMBER_FAMILY_HIERARCHY

# the words of the member's note, named here so the hook imports no member
comptime _AGGLO_WORDS = 17
comptime _CLUSTERS_WORD = 1
comptime _METRIC_WORD = 4
comptime _PREDICTION_WORD = 8
comptime _GIVEN_WORD = 11
comptime _GROUPING_WORD = 20
comptime _FAMILY_WORD = 21
comptime _KIND_WORD = 22
comptime _COUNT_WORD = 23
comptime _METRIC_EUCLIDEAN = -1.0

comptime _TAKES = "an int in the range [1, inf), a clusterer or None"


def birch_clusters_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """Birch n_clusters (module note)."""
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_NONE:
        schema_word_put(words, _GROUPING_WORD, 0.0)
        return
    if value.kind == SCHEMA_VALUE_INT:
        if value.integer < Int64(1):
            _ = schema_hook_refuse(validate, "ValueError: The 'n_clusters' parameter of " + e.name + " must be " + _TAKES
                                   + ". Got " + String(value.integer) + " instead.")
            return
        schema_word_put(words, _GROUPING_WORD, 1.0)
        schema_word_put(words, _CLUSTERS_WORD, Float64(value.integer))
        schema_word_put(words, _METRIC_WORD, _METRIC_EUCLIDEAN)
        schema_word_put(words, _GIVEN_WORD, 1.0)
        return
    if value.kind != SCHEMA_VALUE_ESTIMATOR or len(value.nested) == 0:
        _ = schema_hook_refuse(validate, schema_text_format("TypeError: The 'n_clusters' parameter of {estimator} must be "
                               + String(_TAKES) + ". Got {repr} instead.", value, e.name))
        return
    ref nested = value.nested[0]
    if nested.family < 0:
        _ = schema_hook_refuse(validate, "TypeError: The 'n_clusters' parameter of " + e.name + " names state "
                               + String(Int(value.integer)) + ", which is not a live estimator state of this library")
        return
    if (nested.role != SCHEMA_ESTIMATOR_CLUSTERER or len(nested.words) == 0 or nested.name == "FeatureAgglomeration"
            or nested.name == "Leiden" or nested.name == "Louvain"):
        _ = schema_hook_refuse(validate, "TypeError: The 'n_clusters' parameter of " + e.name + " must be " + _TAKES
                               + ". Got " + nested.name + ", which has no fit_predict that labels the rows of X.")
        return
    if nested.family != MEMBER_FAMILY_HIERARCHY or nested.kind != 0:
        schema_word_put(words, _GROUPING_WORD, 3.0)
        schema_word_put(words, _FAMILY_WORD, Float64(nested.family))
        schema_word_put(words, _KIND_WORD, Float64(nested.kind))
        schema_word_put(words, _COUNT_WORD, Float64(len(nested.words)))
        while len(words) < e.words:  # small-loop(the head words before the tail, once)
            words.append(0.0)
        for w in range(len(nested.words)):  # small-loop(the clusterer's construction words, once per construction)
            words.append(nested.words[w])
        return
    if len(nested.words) < _AGGLO_WORDS:
        _ = schema_hook_refuse(validate, "ValueError: " + e.name + ": the settings of the given " + nested.name
                               + " are not known; make it by name")
        return
    for w in range(1, _AGGLO_WORDS):  # small-loop(the clusterer's settings)
        schema_word_put(words, w, nested.words[w])
    schema_word_put(words, _PREDICTION_WORD, 0.0)
    schema_word_put(words, _GROUPING_WORD, 2.0)
    while len(words) < e.words:  # small-loop(the head words before the tail, once)
        words.append(0.0)
    for w in range(_AGGLO_WORDS, len(nested.words)):  # driver-loop: over the clusterer's connectivity words, once per construction
        words.append(nested.words[w])
