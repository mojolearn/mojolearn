# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISCRIMINANT ANALYSES' PARAMETER HOOK (lane w993; docs/plans/SCHEMA_READER_SPEC.md C16): `covariance_estimator`,
which is None or an estimator with a covariance_ (scikit-learn 1.9.1 sklearn/discriminant_analysis.py `_cov`), into the
member's NEW words (naive_bayes/discriminant_member.mojo module note):

  None                      [7] 0: the covariance of `solver` and `shrinkage`.
  a covariance estimator    [7] how many NEW words it has, [8] its family, [9] its kind, and those words after the
                            thirteen of the head, before the priors: EmpiricalCovariance, ShrunkCovariance, LedoitWolf,
                            OAS, GraphicalLasso, GraphicalLassoCV, MinCovDet, EllipticEnvelope, with their settings as
                            they are when the discriminant analysis is made (the core copies a nested estimator).

Refused: an estimator without a covariance_, in scikit-learn's words, and a GraphicalLassoCV whose list of alphas was lent
by address (its words name the caller's array, which may be gone by the fit) or whose cv is a splitter. The estimator's own values are checked at the
discriminant analysis's fit, in its words (core/member_host_params.mojo `member_host_spec_nested_fit`).

Called by the generated hook dispatch with `(e, at, finals, mut words, validate)` (`validate` False: pack only, never
raise). Once per construction and per fit stage check. Serial by nature.
"""
from core.member_families import MEMBER_FAMILY_COVARIANCE, MEMBER_FAMILY_XDECOMP
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_text_format
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR

# the words of the member's note, named here so the hook imports no member
comptime _COUNT_WORD = 7
comptime _FAMILY_WORD = 8
comptime _KIND_WORD = 9
#: MinCovDet's and EllipticEnvelope's kind (decomposition/xdecomp_member.mojo XDECOMP_KIND_ENVELOPE)
comptime _ROBUST_KIND = 14
#: GraphicalLassoCV (covariance/words.mojo COV_KIND_GLASSO_CV): its words [10] the count of the alphas (negative: lent),
#: [11] 1 when a list of them was given
comptime _GLASSO_CV_KIND = 5
comptime _ALPHAS_WORD = 10
comptime _ALPHAS_GIVEN_WORD = 11
#: its cv: the number of folds (5 for None), negative for a splitter (covariance/covariance_member.mojo `_glasso_splits`)
comptime _CV_WORD = 9


def discriminant_covariance_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                 validate: Bool) raises:
    """The discriminant analyses' covariance_estimator (module note)."""
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_NONE:
        schema_word_put(words, _COUNT_WORD, 0.0)
        return
    if value.kind != SCHEMA_VALUE_ESTIMATOR or len(value.nested) == 0:
        _ = schema_hook_refuse(validate, schema_text_format("TypeError: The 'covariance_estimator' parameter of "
            + "{estimator} must be a covariance estimator of this library or None. Got {repr} instead.", value, e.name))
        return
    ref nested = value.nested[0]
    if nested.family < 0:
        _ = schema_hook_refuse(validate, "TypeError: The 'covariance_estimator' parameter of " + e.name + " names state "
                               + String(Int(value.integer)) + ", which is not a live estimator state of this library")
        return
    var family = nested.family
    if not (family == MEMBER_FAMILY_COVARIANCE or (family == MEMBER_FAMILY_XDECOMP and nested.kind == _ROBUST_KIND)):
        _ = schema_hook_refuse(validate, "ValueError: " + nested.name + " does not have a covariance_ attribute")
        return
    if len(nested.words) == 0:
        _ = schema_hook_refuse(validate, "ValueError: " + e.name + ": the settings of the given " + nested.name
                               + " are not known; make it by name")
        return
    if (family == MEMBER_FAMILY_COVARIANCE and nested.kind == _GLASSO_CV_KIND and len(nested.words) > _ALPHAS_GIVEN_WORD
            and nested.words[_ALPHAS_GIVEN_WORD] != 0.0 and nested.words[_ALPHAS_WORD] < 0.0):
        _ = schema_hook_refuse(validate, "ValueError: " + e.name + " does not take a GraphicalLassoCV with so long a "
                               + "list of alphas: give their number, or a shorter list")
        return
    if family == MEMBER_FAMILY_COVARIANCE and nested.kind == _GLASSO_CV_KIND and len(nested.words) > _CV_WORD and (
            nested.words[_CV_WORD] < 0.0):
        # (a splitter reaches a fit as the splits of that fit's rows; here each class is a fit of its own)
        _ = schema_hook_refuse(validate, "ValueError: " + e.name + " does not take a GraphicalLassoCV with a splitter for "
                               + "cv: give the number of folds")
        return
    schema_word_put(words, _COUNT_WORD, Float64(len(nested.words)))
    schema_word_put(words, _FAMILY_WORD, Float64(family))
    schema_word_put(words, _KIND_WORD, Float64(nested.kind))
    while len(words) < e.words:  # small-loop(the head words before the tail, once)
        words.append(0.0)
    for w in range(len(nested.words)):  # small-loop(the estimator's construction words, once per construction)
        words.append(nested.words[w])
