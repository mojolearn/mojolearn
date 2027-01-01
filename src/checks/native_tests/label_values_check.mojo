# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FIT'S CLASS CODES STAND FOR (core/label_values.mojo), told down a meta-estimator: a fold that lacks a class, the
one output of several, and the group's own words in a plan's option words, for labels that are texts and for numbers. The
values are written out by hand: the texts are "ab" (97 98), "é" (233, two bytes of UTF-8 and one character) and
"abc" (97 98 99)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from core.label_values import (
    label_values_count, label_values_pick, label_values_places, label_values_texts, label_values_told,
)
from core.abi.abi_core import MemberPlan
from core.member_label_texts import member_label_texts
from core.member_labels_types import MemberLabels
from core.meta_words import meta_values_narrow, meta_values_tell


def _texts() raises -> List[Float64]:
    """The three texts as a fit's classes: each one's first byte, then the bytes with a NUL after each."""
    var starts: List[UInt64] = [0, 3, 6]
    var bytes: List[UInt8] = [97, 98, 0, 195, 169, 0, 97, 98, 99, 0]
    return member_label_texts(MemberLabels(starts^, bytes^))


def _same(got: List[Float64], want: List[Float64], what: String) raises:
    """The words after the first, which is a NaN for texts."""
    require(len(got) == len(want) + 1 and label_values_texts(got), what + ": as many words, and texts")
    for i in range(len(want)):  # small-loop(a few words)
        require(got[i + 1] == want[i], what + ": word " + String(i + 1))


def test_the_texts_of_a_fit() raises:
    var told = _texts()
    _same(told, [3.0, 2.0, 1.0, 3.0, 97.0, 98.0, 233.0, 97.0, 98.0, 99.0], "three texts")
    require(label_values_count(told) == 3, "three classes")
    var starts = List[Int]()
    var counts = List[Int]()
    label_values_places(told, starts, counts)
    require(len(starts) == 3 and starts[0] == 5 and starts[1] == 7 and starts[2] == 8, "where each text starts")
    require(len(counts) == 3 and counts[0] == 2 and counts[1] == 1 and counts[2] == 3, "and its characters")


def test_a_fit_that_lacks_a_class() raises:
    _same(label_values_pick(_texts(), [2, 0]), [2.0, 3.0, 2.0, 97.0, 98.0, 99.0, 97.0, 98.0], "the third and the first")
    _same(label_values_pick(_texts(), [-1, 1]), [2.0, 0.0, 1.0, 233.0], "a class no row holds, and the second")
    # (two labels that are one number in float32)
    var numbers: List[Float64] = [-1.0, 100000001.0, 100000002.0]
    var picked = label_values_pick(numbers, [1, 2])
    require(len(picked) == 2 and picked[0] == 100000001.0 and picked[1] == 100000002.0, "numbers")


def test_several_outputs() raises:
    var both = _texts()
    both.extend(_texts())
    require(label_values_count(both) == 6, "two outputs of three classes")
    _same(label_values_pick(both, [4, 5]), [2.0, 1.0, 3.0, 233.0, 97.0, 98.0, 99.0], "the second output's last two")


def test_the_words_of_a_plan() raises:
    var plan = MemberPlan()
    plan.fit_options = [11.0, 12.0]  # (its own option words stay behind the group)
    meta_values_tell(plan, _texts())
    var held: List[Int32] = [0, 1]
    meta_values_narrow(plan, held)
    var told = label_values_told(Int(plan.fit_options.unsafe_ptr()), len(plan.fit_options))
    var want: List[Float32] = [2.0, 2.0, 1.0, 97.0, 98.0, 233.0]
    require(len(told) == 7 and label_values_texts(told), "the first two of a plan told three, as UMAP reads them")
    for i in range(len(want)):  # small-loop(a few words)
        require(told[i + 1] == want[i], "the first two of a plan told three: word " + String(i + 1))
    var last = len(plan.fit_options)
    require(plan.fit_options[last - 2] == 11.0 and plan.fit_options[last - 1] == 12.0, "the plan's own words")
    var untold: List[Float64] = [11.0, 12.0]
    require(len(label_values_told(Int(untold.unsafe_ptr()), 2)) == 0, "a plan told nothing")
    _ = len(untold)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
