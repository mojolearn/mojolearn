# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE EDIT DISTANCE IN SLICES (umap/text_cells.mojo `ug_text_edits`, UMAP target_metric='string'). A device launch fills
some rows of a table and the next goes on from the row the buffer holds, which verify's short texts never need: here the
table is filled one, two and three rows a call, in a row kept every second word as a launch of two threads keeps it, and
answers what one call answers. The distances are the textbook ones, by hand: kitten - sitting 3 (two letters changed, one
added), saturday - sunday 3 (a, t dropped, r changed to n), intention - execution 5 (i dropped, n, t and n changed to e,
x and u, c put in), and a text from the empty one its length."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from umap.sparse_graph_cells import UG_I32P
from umap.text_cells import ug_text_edits, ug_text_pair


def _joined(texts: List[String], mut starts: List[Int32]) -> List[Int32]:
    """The texts' (ASCII) characters one after another, and where each starts."""
    var points = List[Int32]()
    starts.append(Int32(0))
    for k in range(len(texts)):  # small-loop(a few texts)
        var bytes = texts[k].as_bytes()
        for i in range(len(bytes)):  # small-loop(one text's characters)
            points.append(Int32(Int(bytes[i])))
        starts.append(Int32(len(points)))
    return points^


def _edits(points: List[Int32], starts: List[Int32], a: Int, b: Int, longest: Int, deep: Int) -> Int:
    """The distance of the texts a and b, `deep` rows of the table a call, up to `longest` rows."""
    var row = List[Int32](length=2 * (longest + 1), fill=Int32(-7))
    var answer = Int32(-1)
    var lo = 0
    while lo < longest:  # small-loop(the slices)
        answer = ug_text_edits(rebind[UG_I32P](points.unsafe_ptr()), rebind[UG_I32P](starts.unsafe_ptr()),
                               rebind[UG_I32P](row.unsafe_ptr()), 1, 2, a, b, longest, lo, min(lo + deep, longest))
        lo += deep
    _ = len(row)
    return Int(answer)


def test_slices_answer_the_whole_table() raises:
    var texts: List[String] = ["kitten", "sitting", "saturday", "sunday", "intention", "execution", ""]
    var starts = List[Int32]()
    var points = _joined(texts, starts)
    var want: List[Int] = [3, 3, 5]
    var longest = 30  # a cut of ten edits, which no pair here reaches
    for p in range(3):  # small-loop(the pairs)
        for deep in range(1, 4):  # small-loop(the slices' depths)
            require(_edits(points, starts, 2 * p, 2 * p + 1, longest, deep) == want[p], texts[2 * p] + " in slices")
            require(_edits(points, starts, 2 * p + 1, 2 * p, longest, deep) == want[p], texts[2 * p] + ", turned round")
        require(_edits(points, starts, 2 * p, 2 * p + 1, longest, longest) == want[p], texts[2 * p] + " in one call")
    require(_edits(points, starts, 0, 6, longest, 1) == 6 and _edits(points, starts, 6, 0, longest, longest) == 6,
            "a text from the empty one is its length away")


def test_lengths_past_the_cut_need_no_table() raises:
    var texts: List[String] = ["ab", "abcdef"]
    var starts = List[Int32]()
    var points = _joined(texts, starts)
    # the longest text has 12 characters, so the cut is 4, which the two lengths' difference reaches by itself
    require(_edits(points, starts, 0, 1, 12, 12) == 12, "past the cut: the longest text's length")
    require(_edits(points, starts, 0, 1, 13, 13) == 4, "one character more and the cut is not reached")
    require(ug_text_pair(2, 1, 5) == 7 and ug_text_pair(1, 2, 5) == 7, "a pair has one place, either way round")


def test_a_table_longer_than_a_launch() raises:
    # 2,100 characters by a rule, as umap/checks/text_slices_check.mojo has them on the device: "ab" over and over, the
    # same with 500 characters that it does not hold in place of its first 500 (500 edits, one for each of them), and the
    # same without its first character (1 edit). The cut of a longest text of 2,100 is 700 edits.
    var points = List[Int32]()
    var starts: List[Int32] = [0, 2100, 4200, 6299]
    for t in range(3):  # small-loop(the texts)
        for i in range(1 if t == 2 else 0, 2100):  # small-loop(one text's characters)
            points.append(Int32(99) if t == 1 and i < 500 else Int32(97 + i % 2))
    for s in range(2):  # small-loop(two launches, and one)
        var deep = 1996 if s == 0 else 2100
        require(_edits(points, starts, 0, 1, 2100, deep) == 500, "500 characters replaced")
        require(_edits(points, starts, 2, 0, 2100, deep) == 1, "one character dropped")


def test_a_text_no_row_holds_has_no_table() raises:
    var texts: List[String] = ["kitten", "sitting", "saturday"]
    var starts = List[Int32]()
    var points = _joined(texts, starts)
    # the rows hold texts of at most seven characters: the eight of saturday take no row of seven places and one
    require(_edits(points, starts, 2, 0, 7, 7) == 7 and _edits(points, starts, 0, 1, 7, 7) == 3, "past the longest text")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
