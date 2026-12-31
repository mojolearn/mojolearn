# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE TAB-SEPARATED FILE OF THE CATALOG as rows and named columns, and the words of a cell. A leaf over catalog/place.mojo.

A file's first line may be its header: it is when its first cell is the first column's name. A file without one has the columns
its reader knows, in their order. So a column added to a file with a header needs no change here, and a file is read by its
columns' names either way.

Serial by nature: a file of a few thousand lines (about a megabyte), split once."""
from catalog.place import catalog_text


struct TsvTable(Defaultable, Movable):
    """The file's text and, for cell k = row * columns + column, where it starts and ends in it."""

    var text: String
    var starts: List[Int]
    var ends: List[Int]
    var names: List[String]
    var rows: Int

    def __init__(out self):
        self.text = String("")
        self.starts = List[Int]()
        self.ends = List[Int]()
        self.names = List[String]()
        self.rows = 0

    def column(self, name: String) -> Int:
        """The column of that name, -1 for none."""
        for k in range(len(self.names)):  # small-loop(a file's columns: about ten)
            if self.names[k] == name:
                return k
        return -1

    def cell(self, row: Int, column: Int) -> String:
        """One cell's text (a copy)."""
        var k = row * len(self.names) + column
        return String(self.text[byte=self.starts[k]:self.ends[k]])

    def cell_is(self, row: Int, column: Int, wanted: String) -> Bool:
        """Whether a cell is `wanted`, byte for byte."""
        var k = row * len(self.names) + column
        var first = self.starts[k]
        var view = self.text.as_bytes()
        var other = wanted.as_bytes()
        if self.ends[k] - first != len(other):
            return False
        for i in range(len(other)):  # small-loop(one name's bytes)
            if view[first + i] != other[i]:
                return False
        return True

    def cell_before(self, row: Int, other: Int, column: Int) -> Bool:
        """Whether row `row`'s cell sorts before row `other`'s, by their bytes."""
        var a = row * len(self.names) + column
        var b = other * len(self.names) + column
        var view = self.text.as_bytes()
        var na = self.ends[a] - self.starts[a]
        var nb = self.ends[b] - self.starts[b]
        for i in range(min(na, nb)):  # small-loop(one name's bytes)
            var x = view[self.starts[a] + i]
            var y = view[self.starts[b] + i]
            if x != y:
                return x < y
        return na < nb

    def number(self, row: Int, column: Int, file: String) raises -> Int:
        """A cell that is a decimal count (an offset, a length, a set of bits); refused when it is none."""
        var k = row * len(self.names) + column
        var view = self.text.as_bytes()
        var value = 0
        var digits = self.ends[k] - self.starts[k]
        for i in range(self.starts[k], self.ends[k]):  # small-loop(one number's digits)
            var d = Int(view[i]) - 48
            if d < 0 or d > 9:
                digits = 0
                break
            value = value * 10 + d
        if digits < 1 or digits > 18:
            raise Error("ValueError: mojolearn.catalog: " + file + ": the " + self.names[column] + " of its row " + String(row + 1)
                        + " is no count: '" + self.cell(row, column) + "'")
        return value


def tsv_read(path: String, known: List[String], headed: Bool = False) raises -> TsvTable:
    """The table at `path`. `known`: the columns its reader needs, in the order they have in a file without a header; `headed`: the
    file must have one. A line of fewer cells than columns is refused; cells past the last column are passed over."""
    var text = catalog_text(path)
    var starts = List[Int]()
    var ends = List[Int]()
    var names = List[String]()
    var rows = 0
    var lines = 0
    var view = text.as_bytes()
    var n = len(view)
    var at = 0
    while at < n:  # small-loop(the file's lines, once)
        var before = len(starts)
        var first = at
        while at < n and view[at] != 10:  # small-loop(one line's bytes)
            if view[at] == 9:
                starts.append(first)
                ends.append(at)
                first = at + 1
            at += 1
        starts.append(first)
        ends.append(at)
        at += 1
        lines += 1
        var count = len(starts) - before
        if count == 1 and starts[before] == ends[before]:  # an empty line
            _ = starts.pop()
            _ = ends.pop()
            continue
        if len(names) == 0:
            if String(text[byte=starts[0]:ends[0]]) == known[0]:
                for k in range(count):  # small-loop(the header's names)
                    names.append(String(text[byte=starts[k]:ends[k]]))
                starts = List[Int]()
                ends = List[Int]()
                continue
            if headed:
                raise Error("ValueError: mojolearn.catalog: " + path + " has no header line (its first column is " + known[0] + ")")
            names = known.copy()
        if count < len(names):
            raise Error("ValueError: mojolearn.catalog: " + path + ": line " + String(lines) + " has " + String(count) + " of the "
                        + String(len(names)) + " columns")
        for _ in range(count - len(names)):  # small-loop(a later format's further cells)
            _ = starts.pop()
            _ = ends.pop()
        rows += 1
    if len(names) == 0:
        names = known.copy()
    var table = TsvTable()
    table.names = names^
    for k in range(len(known)):  # small-loop(the reader's columns)
        if table.column(known[k]) < 0:
            raise Error("ValueError: mojolearn.catalog: " + path + " has no column " + known[k])
    table.text = text^
    table.starts = starts^
    table.ends = ends^
    table.rows = rows
    return table^


def _in_word(b: UInt8) -> Bool:
    """A letter, a digit, or a byte of a character past ASCII."""
    return (b >= 48 and b <= 57) or (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b >= 128


def text_words(text: String) -> List[String]:
    """The words of a text, each once, in their order: lower case, cut at every character that is no letter and no digit."""
    var low = text.lower()
    var view = low.as_bytes()
    var words = List[String]()
    var first = 0
    for i in range(len(view) + 1):  # small-loop(one question's bytes)
        if i < len(view) and _in_word(view[i]):
            continue
        if i > first:
            var word = String(low[byte=first:i])
            var told = False
            for k in range(len(words)):  # small-loop(one question's words)
                told = told or words[k] == word
            if not told:
                words.append(word^)
        first = i + 1
    return words^


def words_scored(text: String, first: Int, last: Int, wanted: List[String], value: Int, mut best: List[Int]):
    """Each word of `text`'s bytes [first, last) that is `wanted[k]`, letter case apart, raises best[k] to `value`. One read of the
    bytes; nothing is allocated."""
    var view = text.as_bytes()
    var start = first
    for i in range(first, last + 1):  # small-loop(one cell's bytes)
        if i < last and _in_word(view[i]):
            continue
        if i > start:
            for k in range(len(wanted)):  # small-loop(one question's words)
                if best[k] >= value:
                    continue
                var word = wanted[k].as_bytes()
                if len(word) != i - start:
                    continue
                var same = True
                for j in range(len(word)):  # small-loop(one word's bytes)
                    var b = view[start + j]
                    if b >= 65 and b <= 90:
                        b += 32
                    if b != word[j]:
                        same = False
                        break
                if same:
                    best[k] = value
        start = i + 1
