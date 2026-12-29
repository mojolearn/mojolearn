# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CatBoost's `simple_ctr`, `combinations_ctr` and `per_feature_ctr` as text
(lane w1089g).

One description is one string, CatBoost's grammar:

    <type>[:CtrBorderCount=<n>][:CtrBorderType=Uniform][:TargetBorderCount=<n>][:TargetBorderType=<type>][:Prior=<a>[/<b>]]...

read ONCE, when the estimator is constructed (`ctr_descriptions_words`, from
gbdt/gbdt_schema.mojo). What the grammar takes and refuses is what CatBoost
1.2.10's CPU trainer answered (Q34, Q36 to Q39 of w1089's probes): the
parameter names in any case, Prior more than once and every other one once, a
prior's weight 1 and nothing else, no target borders on a counting type, the
CTR columns' own borders Uniform. A form that trainer crashes on
(TargetBorderCount=0, an empty list) is refused here in words, and so are the
two whose columns this library cannot hold (CtrBorderCount 0 and above 255).
A dict and a list of lists are refused by CatBoost ("Not a string") and here.

`per_feature_ctr` (lane w1089h) is a list of the same descriptions, each behind
the column it is for: '<feature>:<description>', the feature's place among ALL
columns of X, numeric ones counted (Q43: with a numeric column 0 and
categorical columns 1 and 2, 1 and 2 are taken, 0 "is not categorical" and 3
"does not exist"). The feature's statistics are
that description's in place of simple_ctr's (Q37: its columns are the
description's alone); its combinations stay combinations_ctr's. CatBoost reads
the LAST of two descriptions of one feature and says nothing of the first; the
second is refused here.

What travels is WORDS (the config's text, the request's TWELFTH option string,
gbdt/fit_request.mojo `GbdtFitArgs.strs`; the eleven before it in full): the
three lists' lengths (simple, combinations, per feature; 0: the parameter was
left unset, the fit's own default list), the column of each per-feature
description, then per description, the three lists in that order, its type
(`ctr.mojo` CTR_*), its columns' border
count, the target's border count and border type (EBorderSelectionType, 1 to
7), its number of priors, and each prior's float32 bits. Both columns read
them with one body (`TCatFeatureParams.of_words`,
gbdt/options/catboost_options.mojo). GPU-free; no row is touched.
"""

from std.math import isfinite
from std.memory import bitcast

from core.member_schema_text import schema_parse_float
from gbdt.ctrs.ctr import (
    CTR_BINARIZED_TARGET_MEAN_VALUE,
    CTR_BORDERS,
    CTR_BUCKETS,
    CTR_COUNTER,
    CTR_FEATURE_FREQ,
    ctr_reads_target,
    ctr_type_name,
    get_default_priors,
)

comptime _TYPES_TEXT = "Borders, Buckets, BinarizedTargetMeanValue, Counter and FeatureFreq"


def _border_type_code(name: String) -> Int:
    """EBorderSelectionType's value of a name (`ctr_binarization.mojo`
    BORDER_SELECTION_*, whose order this is), 0 for no such type."""
    var names: List[String] = ["Median", "GreedyLogSum", "UniformAndQuantiles", "MinEntropy", "MaxLogSum",
                               "Uniform", "GreedyMinEntropy"]
    for i in range(len(names)):  # small-loop(seven names)
        if names[i] == name:
            return i + 1
    return 0


def _count_of(shown: String, key: String, text: String) raises -> Int:
    """A border count: a whole number from 1 to 255."""
    var parsed = schema_parse_float(text)
    if parsed.ok and parsed.number >= 1.0 and parsed.number <= 255.0:
        var whole = Int(parsed.number)
        if Float64(whole) == parsed.number:
            return whole
    raise Error(shown + ": " + key + " must be a whole number from 1 to 255, got '" + text + "'")


def _prior_of(shown: String, text: String) raises -> Float32:
    """`<a>` or `<a>/<b>`: the prior's value; its weight is 1."""
    var cut = text.find("/")
    var value = text
    if cut >= 0:
        value = String(text[byte=0:cut])
        var weight = schema_parse_float(String(text[byte=cut + 1:text.byte_length()]))
        if not weight.ok or weight.number != 1.0:
            raise Error(shown + ": Error: CPU could use only 1 as denom for ctrs currently; write Prior=<value>/1")
    var parsed = schema_parse_float(value)
    if not parsed.ok or not isfinite(Float32(parsed.number)):
        raise Error(shown + ": Prior must be a finite number, or <number>/1, got '" + text + "'")
    return Float32(parsed.number)


def _one_description(name: String, text: String) raises -> String:
    """One description's words."""
    var shown = "ValueError: mojolearn: " + name + "='" + text + "'"
    var parts = text.split(":")
    var type_name = String(parts[0])
    var ctr_type = -1
    for t in range(6):  # small-loop(ECtrType: six types)
        if ctr_type_name(t) == type_name:
            ctr_type = t
    if ctr_type < 0:
        raise Error(shown + ": Key '" + type_name + "' not found in enum ECtrType; the values it takes are "
            + _TYPES_TEXT)
    if ctr_type != CTR_BORDERS and ctr_type != CTR_BUCKETS and ctr_type != CTR_BINARIZED_TARGET_MEAN_VALUE and (
        ctr_type != CTR_COUNTER and ctr_type != CTR_FEATURE_FREQ
    ):
        raise Error(shown + ": Ctr type " + type_name + " is not implemented on CPU yet; the values it takes are "
            + _TYPES_TEXT)
    var borders = 15
    var target_borders = 1
    var target_type = 4  # MinEntropy
    var priors = List[Float32]()
    var seen = List[Bool](length=4, fill=False)
    for k in range(1, len(parts)):  # small-loop(one description's parameters)
        var part = String(parts[k])
        var eq = part.find("=")
        if eq < 1 or eq + 1 >= part.byte_length():
            raise Error(shown + ": '" + part + "' is not <parameter>=<value>")
        var key = String(part[byte=0:eq])
        var value = String(part[byte=eq + 1:part.byte_length()])
        var word = key.lower()
        if word == "prior":
            priors.append(_prior_of(shown, value))
            continue
        var which = -1
        if word == "ctrbordercount":
            which = 0
        elif word == "ctrbordertype":
            which = 1
        elif word == "targetbordercount":
            which = 2
        elif word == "targetbordertype":
            which = 3
        if which < 0:
            raise Error(shown + ": Unknown ctr param name: " + key)
        if seen[which]:
            raise Error(shown + ": Duplicate param: " + key)
        seen[which] = True
        if which >= 2 and not ctr_reads_target(ctr_type):
            raise Error(shown + ": Target borders options are unsupported for counter ctr")
        if which == 0:
            borders = _count_of(shown, key, value)
        elif which == 1:
            if ctr_type == CTR_FEATURE_FREQ:
                raise Error(shown + ": FeatureFreq's borders are MinEntropy for a feature and Median for a feature"
                    + " combination; leave CtrBorderType out")
            if value != "Uniform":
                raise Error(shown + ": Error: custom ctr binarization is not supported on CPU yet; CtrBorderType"
                    + " takes Uniform")
        elif which == 2:
            target_borders = _count_of(shown, key, value)
        else:
            target_type = _border_type_code(value)
            if target_type == 0:
                raise Error(shown + ": TargetBorderType takes Median, GreedyLogSum, UniformAndQuantiles, MinEntropy,"
                    + " MaxLogSum, Uniform or GreedyMinEntropy")
    if len(priors) == 0:
        var defaults = get_default_priors(ctr_type)
        for p in range(len(defaults)):  # small-loop(at most three default priors)
            priors.append(defaults[p].numerator)
    var words = (String(ctr_type) + " " + String(borders) + " " + String(target_borders) + " " + String(target_type)
                 + " " + String(len(priors)))
    for p in range(len(priors)):  # small-loop(one description's priors)
        words += " " + String(Int(bitcast[DType.uint32](priors[p])))
    return words^


def ctr_words_of_request(strs: List[String]) -> String:
    """The request's twelfth option string, "" without one. Once per fit, by
    each image."""
    if len(strs) < 12:
        return String("")
    return strs[11]


def ctr_described_features(words: String) raises -> List[Int]:
    """The columns `per_feature_ctr` describes, from the words; empty without
    it. The fit asks them against its own columns (gbdt/gbdt_member.mojo),
    once per fit that gives one of the three parameters."""
    var out = List[Int]()
    if words == "":
        return out^
    var at = words.split(" ")
    for k in range(Int(String(at[2]))):  # small-loop(the features described)
        out.append(Int(String(at[3 + k])))
    return out^


def _feature_and_description(text: String, mut feature: Int) raises -> String:
    """A `per_feature_ctr` text's description; its column into `feature`."""
    var cut = text.find(":")
    if cut > 0 and cut + 1 < text.byte_length():
        var parsed = schema_parse_float(String(text[byte=0:cut]))
        if parsed.ok and parsed.number >= 0.0 and parsed.number <= 2147483647.0:
            feature = Int(parsed.number)
            if Float64(feature) == parsed.number:
                return String(text[byte=cut + 1:text.byte_length()])
    raise Error("ValueError: mojolearn: per_feature_ctr='" + text + "': write '<column index>:<description>', such as "
        + "'0:Borders:Prior=0.5/1'")


def ctr_descriptions_words(
    simple: List[String], combinations: List[String], per_feature: List[String]
) raises -> String:
    """The words of the three lists; an EMPTY list stands for a parameter left
    unset (a list given empty is refused where it is read). "" for three unset
    ones: then nothing is sent and the fit is the one without them."""
    if len(simple) == 0 and len(combinations) == 0 and len(per_feature) == 0:
        return String("")
    var words = String(len(simple)) + " " + String(len(combinations)) + " " + String(len(per_feature))
    var features = List[Int]()
    var described = List[String]()
    for i in range(len(per_feature)):  # small-loop(the descriptions given)
        var feature = 0
        described.append(_feature_and_description(per_feature[i], feature))
        for k in range(len(features)):  # small-loop(the features described before it)
            if features[k] == feature:
                raise Error("ValueError: mojolearn: per_feature_ctr describes feature " + String(feature)
                    + " twice; a feature takes one description (CatBoost would read the last alone)")
        features.append(feature)
        words += " " + String(feature)
    for i in range(len(simple)):  # small-loop(the descriptions given)
        words += " " + _one_description(String("simple_ctr"), simple[i])
    for i in range(len(combinations)):  # small-loop(the descriptions given)
        words += " " + _one_description(String("combinations_ctr"), combinations[i])
    for i in range(len(described)):  # small-loop(the descriptions given)
        words += " " + _one_description(String("per_feature_ctr"), described[i])
    return words^
