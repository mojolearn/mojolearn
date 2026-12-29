# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE CLASS CODES OF ONE FIT STAND FOR, as float64 words by class: what a meta-estimator tells the fits below it
(core/meta_words.mojo, THE NUMBERS THE CLASSES OF ONE FIT STAND FOR) whose estimator reads the labels themselves. A
Pipeline's step that reads y as numbers reads the numbers; UMAP reads the texts (target_metric='string') or which class
is the label -1 (target_metric='categorical'); a class_weight dict and a DummyClassifier's constant are keyed by the labels
(core/member_plan_cw.mojo `member_plan_cw_rekey`). Two forms, of one output or of several one after another:

  labels that are numbers   the number of each class
  labels that are texts     [a NaN, K, the characters of each of the K texts, then their characters as Unicode code points,
                            one text after another] (core/member_label_texts.mojo writes it)

A label is never a NaN (the encoders refuse one), so the first word tells the two apart. An integer label below 2^53 is its
float64 exactly (float32 words, as these were, are the same number for 100000001 and 100000002: two classes of one key). A
leaf both the meta-estimators and UMAP's member import: no family, no state, no Python. Metadata of one fit."""
from core.member_convert import member_convert
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.step_words import StepWords

#: the first word of the group that tells them in a nested fit's option words: [it, how many words follow, the words]
comptime META_VALUES_MARK: Float64 = -9.8e300
comptime LABEL_TEXTS_REFUSED = "ValueError: UMAP target_metric='string' reads one text per row of y: at most 16777215 different texts, each of at most 16777215 characters"


@always_inline
def label_values_texts(values: List[Float64]) -> Bool:
    """Whether they are texts."""
    return len(values) > 1 and values[0] != values[0]


@always_inline
def label_values_texts(values: List[Float32]) -> Bool:
    """`label_values_texts` of the words as UMAP reads them (`label_values_told`)."""
    return len(values) > 1 and values[0] != values[0]


def label_values_count(values: List[Float64]) -> Int:
    """How many classes they tell, of every output together."""
    if not label_values_texts(values):
        return len(values)
    var count = 0
    var at = 0
    while at + 1 < len(values):  # small-loop(the outputs' tables)
        var k = Int(values[at + 1])
        var past = at + 2 + k
        for c in range(k):  # small-loop(one output's classes)
            past += Int(values[at + 2 + c])
        count += k
        at = past
    return count


def label_values_places(values: List[Float64], mut starts: List[Int], mut counts: List[Int]):
    """Where each text's characters start in `values` (texts) and how many they are, one output's after another."""
    var at = 0
    while at + 1 < len(values):  # small-loop(the outputs' tables)
        var k = Int(values[at + 1])
        var past = at + 2 + k
        for c in range(k):  # small-loop(one output's classes)
            starts.append(past)
            counts.append(Int(values[at + 2 + c]))
            past += Int(values[at + 2 + c])
        at = past


def label_values_pick(values: List[Float64], places: List[Int32]) -> List[Float64]:
    """What the classes 0, 1, .. of another fit stand for, class c of it being class `places[c]` of `values` (numbered one
    output's after another). A place that is none of them: the number 0, or an empty text (no row holds such a class). Once
    per fit that lacks a class, or of several outputs."""
    var picked = List[Float64]()
    if not label_values_texts(values):
        for c in range(len(places)):  # small-loop(the classes)
            var p = Int(places[c])
            picked.append(values[p] if p >= 0 and p < len(values) else Float64(0.0))
        return picked^
    var starts = List[Int]()
    var counts = List[Int]()
    label_values_places(values, starts, counts)
    picked.append(values[0])
    picked.append(Float64(len(places)))
    for c in range(len(places)):  # small-loop(the classes)
        var p = Int(places[c])
        picked.append(Float64(counts[p]) if p >= 0 and p < len(counts) else Float64(0.0))
    for c in range(len(places)):  # small-loop(the classes)
        var p = Int(places[c])
        for i in range(counts[p] if p >= 0 and p < len(counts) else 0):  # small-loop(one text's characters)
            picked.append(values[starts[p] + i])
    return picked^


def label_values_group(values: List[Float64]) -> List[Float64]:
    """The group of option words that tells a fit `values` (none: its codes are the labels)."""
    var words = List[Float64](capacity=2 + len(values))
    words.append(META_VALUES_MARK)
    words.append(Float64(len(values)))
    for i in range(len(values)):  # small-loop(the classes, or their texts' characters)
        words.append(values[i])
    return words^


def label_values_told(params: Int, count: Int) raises -> List[Float32]:
    """The words a meta-estimator told the fit of an estimator that is none itself (UMAP, which reads them as float32), in
    its `count` option words at address `params` (0: none); empty when it told nothing, or that the codes are the labels.
    One copy, once per such fit."""
    var told = List[Float32](length=_told_count(params, count), fill=0.0)
    if len(told) > 0:
        member_convert(params + 16, MEMBER_F64, 1, Int(told.unsafe_ptr()), MEMBER_F32, len(told), 1, False)
    _ = len(told)  # written through its address above
    return told^


def label_values_told_whole(params: Int, count: Int) raises -> List[Float64]:
    """`label_values_told` in the float64 words they are told in: a number compared with one the caller gave (Harmony's
    reference_values)."""
    var told = List[Float64](length=_told_count(params, count), fill=0.0)
    if len(told) > 0:
        member_convert(params + 16, MEMBER_F64, 1, Int(told.unsafe_ptr()), MEMBER_F64, len(told), 1, False)
    _ = len(told)  # written through its address above
    return told^


def _told_count(params: Int, count: Int) -> Int:
    """How many words the first group of the `count` option words at `params` tells; 0 where it is no such group."""
    if params == 0 or count < 2:
        return 0
    var words = StepWords(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params))
    if words.load(0) != META_VALUES_MARK:
        return 0
    return min(Int(words.load(1)), count - 2)
