# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The added-token split of a tokenizer pipeline: the text cut at the added
tokens' contents, leftmost first, the longest at one place.

A token with `normalized` false is looked for in the raw text, before the
normalizer; one with it true in each section's normalized text, its own
content normalized the same way. `lstrip` / `rstrip` take the white space
beside the token into it, `single_word` passes over a match with a word
character beside it. A special token takes part only with allow_special.

The contents are one trie a text, so a position costs at most the longest
content, whatever the number of tokens, and a byte no token starts with costs
one look. Serial by nature: where a match is looked for depends on where the
one before it ended."""
from tokenizer.impl.unicode_steps import (
    StepTables, char_at, char_before, UC_LETTER, UC_MARK, UC_ND, UC_NL, UC_PC,
)
from tokenizer.step_types import Pieces
from tokenizer.vocab import added_white_space


struct ContentTrie(Copyable, Movable):
    """The contents one text is searched for."""

    var root: List[Int]
    """The node after each first byte, 0 for none."""
    var edges: Dict[Int, Int]
    """(node << 8 | byte) to node."""
    var token: List[Int]
    """The token a node ends, -1 for none."""

    def __init__(out self):
        self.root = List[Int](length=256, fill=0)
        self.edges = Dict[Int, Int]()
        self.token = [-1]

    def add(mut self, content: Span[UInt8, _], token: Int):
        """One content; of two equal ones the first holds."""
        if len(content) == 0:
            return
        var node = 0
        for i in range(len(content)):  # small-loop(one content's bytes, at load)
            var byte = Int(content[i])
            var next = 0
            if i == 0:
                next = self.root[byte]
            else:
                var found = self.edges.get((node << 8) | byte)
                if found:
                    next = found.value()
            if next == 0:
                next = len(self.token)
                self.token.append(-1)
                if i == 0:
                    self.root[byte] = next
                else:
                    self.edges[(node << 8) | byte] = next
            node = next
        if self.token[node] < 0:
            self.token[node] = token


struct AddedTokens(Copyable, Movable):
    """The file's added tokens, in its order."""

    var arena: List[UInt8]
    var offset: List[Int]
    var length: List[Int]
    var id: List[Int]
    var special: List[Bool]
    var normalized: List[Bool]
    var lstrip: List[Bool]
    var rstrip: List[Bool]
    var single_word: List[Bool]
    var index_of: Dict[Int, Int]
    """id to token; of two with one id the later."""
    var raw: ContentTrie
    var after: ContentTrie
    """The contents looked for in normalized text."""

    def __init__(out self):
        self.arena = List[UInt8]()
        self.offset = List[Int]()
        self.length = List[Int]()
        self.id = List[Int]()
        self.special = List[Bool]()
        self.normalized = List[Bool]()
        self.lstrip = List[Bool]()
        self.rstrip = List[Bool]()
        self.single_word = List[Bool]()
        self.index_of = Dict[Int, Int]()
        self.raw = ContentTrie()
        self.after = ContentTrie()

    def count(self) -> Int:
        return len(self.id)

    def add(
        mut self, content: Span[UInt8, _], id: Int, special: Bool, normalized: Bool, lstrip: Bool, rstrip: Bool,
        single_word: Bool,
    ):
        self.index_of[id] = len(self.id)
        self.offset.append(len(self.arena))
        self.length.append(len(content))
        self.arena.extend(content)
        self.id.append(id)
        self.special.append(special)
        self.normalized.append(normalized)
        self.lstrip.append(lstrip)
        self.rstrip.append(rstrip)
        self.single_word.append(single_word)

    def of_id(self, id: Int) -> Int:
        var found = self.index_of.get(id)
        return found.value() if found else -1

    def _longest_at(self, trie: ContentTrie, text: Span[UInt8, _], p: Int, allow_special: Bool, mut stop: Int) -> Int:
        """The token of the longest content at `p` that takes part, its end in
        `stop`; -1 for none."""
        var node = trie.root[Int(text[p])]
        var best = -1
        var q = p + 1
        while node != 0:  # small-loop(one content's bytes)
            var token = trie.token[node]
            if token >= 0 and (allow_special or not self.special[token]):
                best = token
                stop = q
            if q == len(text):
                break
            var found = trie.edges.get((node << 8) | Int(text[q]))
            node = found.value() if found else 0
            q += 1
        return best

    def split(
        self, text: Span[UInt8, _], raw: Bool, moved: Bool, allow_special: Bool, tables: StepTables, mut dst: Pieces
    ):
        """The text's sections and the added tokens between them, appended to
        `dst`. `raw`: the raw text's tokens, else the normalized text's;
        `moved`: the text does not start at offset 0 of the original."""
        if raw:
            self._split(self.raw, text, moved, allow_special, tables, dst)
        else:
            self._split(self.after, text, moved, allow_special, tables, dst)

    def _split(
        self, trie: ContentTrie, text: Span[UInt8, _], moved: Bool, allow_special: Bool, tables: StepTables,
        mut dst: Pieces,
    ):
        var n = len(text)
        var began = 0  # the section not yet appended starts here
        var p = 0
        if len(trie.token) == 1:
            p = n  # no content to look for
        while p < n:  # small-loop(one text's bytes)
            if trie.root[Int(text[p])] == 0:
                p += 1
                continue
            var stop = p
            var token = self._longest_at(trie, text, p, allow_special, stop)
            if token < 0:
                p += 1
                continue
            var lo = p
            var hi = stop
            p = stop
            if self.single_word[token]:
                if lo > 0 and is_word_char(char_before(text, lo)[0], tables):
                    continue
                if hi < n and is_word_char(char_at(text, hi)[0], tables):
                    continue
            if self.lstrip[token]:
                while lo > began:  # small-loop(the white space before one token)
                    var s = char_before(text, lo)
                    if not added_white_space(s[0]):
                        break
                    lo -= s[1]
                lo = max(lo, began)
            if self.rstrip[token]:
                while hi < n:  # small-loop(the white space after one token)
                    var s = char_at(text, hi)
                    if not added_white_space(s[0]):
                        break
                    hi += s[1]
            if began < lo:
                dst.add(text[began:lo], began == 0 and not moved)
            dst.add_fixed(self.id[token])
            began = hi
        if began < n:
            dst.add(text[began:n], began == 0 and not moved)


def is_word_char(cp: Int, tables: StepTables) -> Bool:
    """`\\w` as single_word reads it: Alphabetic, Mark, Decimal_Number,
    Connector_Punctuation, Join_Control (`need_characters` first)."""
    if cp < 0:
        return False
    return (
        tables.is_in(cp, UC_LETTER | UC_MARK | (1 << UC_ND) | (1 << UC_NL) | (1 << UC_PC))
        or cp == 0x200C or cp == 0x200D or (cp >= 0x24B6 and cp <= 0x24E9) or (cp >= 0x1F130 and cp <= 0x1F149)
        or (cp >= 0x1F150 and cp <= 0x1F169) or (cp >= 0x1F170 and cp <= 0x1F189)
    )
