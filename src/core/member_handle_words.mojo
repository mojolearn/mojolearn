# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A LEAF MEMBER'S NEW WORDS HOLD A STATE'S HANDLE (lane w1072), read from the words alone: a class of another
family than the meta-estimators may take an estimator (GradientBoosting*'s init, RANSACRegressor's estimator), and its
word then names a state of THIS process. A model file writes such a word as 0 and its load puts the word of the state
made by the load in its place (core/member_meta_archive.mojo); the digest hashes it as 0 (core/member_digest.mojo).

Constants and one arithmetic rule per class; two integer compares for every other class."""
from core.gbdt_names import (
    GBDT_KIND_CLASSIFIER, GBDT_KIND_HIST_CLASSIFIER, GBDT_KIND_HIST_REGRESSOR, GBDT_KIND_REGRESSOR,
)
from core.member_families import MEMBER_FAMILY_GBDT, MEMBER_FAMILY_LINEAR_EXT

#: RANSACRegressor's kind word, its word count and its `estimator` word (x_linear/linext_words.mojo LX_KIND_RANSAC,
#: LX_RANSAC_WORDS and the layout note), named here as the member's ABI words: the core imports no family's module
comptime _RANSAC_KIND = 6
comptime _RANSAC_WORDS = 14
comptime _RANSAC_ESTIMATOR = 13


def member_handle_word(family: Int, words: List[Float64]) -> Int:
    """The index of the word of `words` that holds a state's handle bits (0.0: none given), or -1 for a class that has no
    such word."""
    var n = len(words)
    if family == MEMBER_FAMILY_LINEAR_EXT:
        return _RANSAC_ESTIMATOR if n == _RANSAC_WORDS and Int(words[0]) == _RANSAC_KIND else -1
    if family != MEMBER_FAMILY_GBDT or n < 4:
        return -1
    var kind = Int(words[0])
    if (kind != GBDT_KIND_CLASSIFIER and kind != GBDT_KIND_REGRESSOR and kind != GBDT_KIND_HIST_CLASSIFIER
            and kind != GBDT_KIND_HIST_REGRESSOR):
        return -1
    # the last of the scikit-learn words, before [cat, hot, C, H] (gbdt/gbdt_sk_words.mojo GBDT_SK_W_INIT)
    var at = n - 3 - Int(words[n - 2]) - Int(words[n - 1])
    return at if at > 0 and at < n - 2 else -1


def member_handle_words_saved(family: Int, words: List[Float64]) -> List[Float64]:
    """`words` as a file holds them: the handle's word 0. A copy, once per saved state that has such a word."""
    var saved = words.copy()
    var at = member_handle_word(family, saved)
    if at >= 0:
        saved[at] = 0.0
    return saved^


def member_handle_words_loaded(family: Int, saved: List[Float64], made: List[Float64]) raises -> List[Float64]:
    """The words of a nested leaf state a load makes: the file's (`saved`), with the handle's word of the plan the load
    admitted (`made`), whose state is live here. Refused when the two do not agree on whether there is one. A copy, once
    per nested leaf state of a load."""
    var words = saved.copy()
    var at = member_handle_word(family, words)
    if at < 0:
        return words^
    var here = member_handle_word(family, made)
    if here < 0:
        raise Error("ValueError: mojolearn: the model bytes hold a nested estimator of another class than this "
            + "estimator holds there")
    words[at] = made[here]
    return words^
